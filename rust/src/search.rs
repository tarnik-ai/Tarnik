//! Optional DuckDuckGo search on explicit request.
use axum::body::{Body, Bytes, to_bytes};
use axum::http::{Request, Response, Uri};
use hyper_rustls::HttpsConnectorBuilder;
use hyper_util::client::legacy::{
    Client,
    connect::{HttpConnector, dns::Name},
};
use hyper_util::rt::TokioExecutor;
use quick_xml::{
    Reader,
    escape::{resolve_predefined_entity, unescape},
    events::Event,
};
use serde_json::{Value, json};
use std::{io, net::IpAddr, time::Duration};

const HOST: &str = "html.duckduckgo.com";
const MAX_PAGE: usize = 2_000_000;

fn public(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(a) => {
            !a.is_private()
                && !a.is_loopback()
                && !a.is_link_local()
                && !a.is_documentation()
                && !matches!(
                    a.octets(),
                    [0 | 224.., ..] | [100, 64..=127, ..] | [198, 18 | 19, ..] | [192, 0, 0, _]
                )
        }
        IpAddr::V6(a) => {
            matches!(a.segments(), [0x2000..=0x3fff, ..])
                && !matches!(a.segments(), [0x2001, 0xdb8, ..] | [0x2002, ..])
        }
    }
}

fn provider_request(query: &str) -> Request<Body> {
    let form = form_urlencoded::Serializer::new(String::new())
        .append_pair("q", query)
        .append_pair("kl", "wt-wt")
        .finish();
    Request::post(format!("https://{HOST}/html/"))
        .header(
            "User-Agent",
            "Mozilla/5.0 (X11; Linux x86_64) qwen4_fast-local-search/1.0",
        )
        .header("Accept", "text/html,application/xhtml+xml")
        .header("Accept-Language", "en-US,en;q=0.8")
        .header("Content-Type", "application/x-www-form-urlencoded")
        .body(Body::from(form))
        .expect("constant search endpoint and headers")
}

async fn page(response: Response<Body>) -> Result<Bytes, String> {
    let status = response.status();
    if !status.is_success() {
        return Err(format!("search provider returned HTTP {}", status.as_u16()));
    }
    to_bytes(response.into_body(), MAX_PAGE)
        .await
        .map_err(|_| "invalid or oversized search response".into())
}

async fn fetch(query: &str) -> Result<Bytes, String> {
    // Resolve only the provider and hand the filtered addresses to Hyper
    // directly. No proxy, cookies, redirect following or result URL fetches.
    let resolver = tower::service_fn(|name: Name| async move {
        if name.as_str() != HOST {
            return Err(io::Error::other("unexpected search host"));
        }
        Ok(tokio::net::lookup_host((HOST, 443))
            .await?
            .filter(|a| public(a.ip())))
    });
    let mut http = HttpConnector::new_with_resolver(resolver);
    http.enforce_http(false); // Accept the HTTPS scheme passed through by the TLS wrapper below.
    let tls = HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_only()
        .enable_http1()
        .wrap_connector(http);
    let client = Client::builder(TokioExecutor::new()).build(tls);
    let response = client
        .request(provider_request(query))
        .await
        .map_err(|_| "search unavailable (offline?)")?;
    page(response.map(Body::new)).await
}

fn clean(text: &str, limit: usize) -> String {
    text.split_whitespace()
        .flat_map(|word| std::iter::once(' ').chain(word.chars()))
        .skip(1)
        .take(limit)
        .collect()
}

fn parameters(body: &Value) -> Result<(String, usize), String> {
    if !body.is_object() {
        return Err("Invalid JSON body: body must be a JSON object".into());
    }
    let query = body["query"]
        .as_str()
        .filter(|q| !q.trim().is_empty())
        .ok_or("`query` must be a non-empty string")?;
    let max = match &body["max_results"] {
        Value::Number(n) => n.as_f64().unwrap_or(5.0) as i64,
        Value::String(s) => s.trim().parse().unwrap_or(5),
        Value::Bool(b) => i64::from(*b),
        _ => 5,
    };
    Ok((
        clean(query, 500),
        if max == 0 {
            5
        } else {
            max.clamp(1, 10) as usize
        },
    ))
}

pub async fn search(body: Value) -> Result<Value, String> {
    let (query, max) = parameters(&body)?;
    let error = match tokio::time::timeout(Duration::from_secs(8), fetch(&query)).await {
        Ok(Ok(bytes)) => {
            let results = parse(&String::from_utf8_lossy(&bytes), max);
            if !results.is_empty() {
                return Ok(json!({"query":query,"results":results}));
            }
            "no results".into()
        }
        Ok(Err(reason)) => reason,
        Err(_) => "search timed out".into(),
    };
    Ok(json!({"query":query,"results":[],"error":error}))
}

fn result_url(href: &str) -> Option<String> {
    let href = href.trim();
    let mut url = match href {
        s if s.starts_with("//") => format!("https:{s}"),
        s if s.starts_with('/') => format!("https://duckduckgo.com{s}"),
        _ => href.to_owned(),
    };
    for step in 0..2 {
        let uri = url.parse::<Uri>().ok()?;
        if !matches!(uri.scheme_str(), Some("http" | "https"))
            || uri.authority()?.as_str().contains('@')
        {
            return None;
        }
        let host = uri.host()?.trim_end_matches('.').to_ascii_lowercase();
        if host == "duckduckgo.com" || host.ends_with(".duckduckgo.com") {
            if uri.path().contains("y.js") || uri.query().unwrap_or_default().contains("ad_domain")
            {
                return None;
            }
            if uri.path().starts_with("/l/") {
                if step != 0 {
                    return None;
                }
                url = form_urlencoded::parse(uri.query()?.as_bytes())
                    .find(|(k, _)| k == "uddg")?
                    .1
                    .into_owned();
                continue;
            }
        }
        if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
            if !public(ip) {
                return None;
            }
        } else {
            let (_, tld) = host.rsplit_once('.')?;
            if matches!(tld, "local" | "localhost" | "internal")
                || !tld.starts_with(|c: char| c.is_ascii_alphabetic())
            {
                return None;
            }
        }
        return Some(url.chars().take(2000).collect());
    }
    None
}

fn inner(reader: &mut Reader<&[u8]>, tag: &str, limit: usize) -> String {
    let mut text = String::new();
    let mut depth = 1;
    while depth > 0 {
        match reader.read_event() {
            Ok(Event::Start(t)) if t.name().as_ref().eq_ignore_ascii_case(tag) => depth += 1,
            Ok(Event::End(t)) if t.name().as_ref().eq_ignore_ascii_case(tag) => depth -= 1,
            Ok(Event::Text(t)) => text.push_str(&t),
            Ok(Event::GeneralRef(r)) => {
                if let Ok(Some(ch)) = r.resolve_char_ref() {
                    text.push(ch);
                } else if let Some(entity) = resolve_predefined_entity(&r) {
                    text.push_str(entity);
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    clean(&text, limit)
}

fn parse(html: &str, max: usize) -> Vec<Value> {
    let mut reader = Reader::from_str(html);
    // The HTML result page contains unclosed void elements and bare '&'.
    let cfg = reader.config_mut();
    cfg.check_end_names = false;
    cfg.allow_unmatched_ends = true;
    cfg.allow_dangling_amp = true;
    let mut results = Vec::<Value>::new();
    let mut want_snippet = false;
    loop {
        let tag = match reader.read_event() {
            Ok(Event::Start(t)) => t,
            Ok(Event::Eof) | Err(_) => break,
            _ => continue,
        };
        let name = tag.name();
        if name.as_ref().eq_ignore_ascii_case("script")
            || name.as_ref().eq_ignore_ascii_case("style")
        {
            let _ = reader.read_to_end(name);
            continue;
        }
        let (mut title, mut snippet) = (false, false);
        let mut href = String::new();
        for attr in tag.html_attributes().with_checks(false).flatten() {
            if attr.key.as_ref().eq_ignore_ascii_case("class") {
                for class in attr.value.split_ascii_whitespace() {
                    title |= matches!(class, "result__a" | "result-link");
                    snippet |= matches!(class, "result__snippet" | "result-snippet");
                }
            } else if attr.key.as_ref().eq_ignore_ascii_case("href") {
                href = attr.value.into_owned();
            }
        }
        if title && name.as_ref().eq_ignore_ascii_case("a") {
            if results.len() >= max {
                break;
            }
            want_snippet = false;
            let title = inner(&mut reader, name.as_ref(), 300);
            let href = unescape(&href).unwrap_or_else(|_| href.as_str().into());
            if let Some(url) = result_url(&href)
                && !title.is_empty()
                && !results.iter().any(|r| r["url"] == url)
            {
                results.push(json!({"title":title,"url":url,"snippet":""}));
                want_snippet = true;
            }
        } else if snippet && want_snippet {
            let text = inner(&mut reader, name.as_ref(), 600);
            want_snippet = text.is_empty();
            if let Some(row) = results.last_mut() {
                row["snippet"] = Value::String(text);
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    const HTML: &str = r#"
      <!DOCTYPE html><html><head><meta charset="utf-8"></head><body>
      <a class="result__a extra" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa%3Fq%3D1%26x%3D2&amp;rut=ignored">
        First &amp; <b>second</b></a>
      <a class="result__snippet">foo <span>bar</span> &nbsp; &#x4E2D;</a>
      <a class="result__a" href="https://example.org/a?q=1&amp;x=2">duplicate</a>
      <a class="result__a" href="/y.js?ad_domain=ad.example.org">paid</a>
      <a class="result-link" href="https://example.net/docs">Docs</a>
      <td class="result-snippet"> More
          words </td>
      <a class="result-link" href="javascript:void(0)">tracking</a>
      </body></html>"#;

    #[test]
    fn html_and_lite_results() {
        let rows = parse(HTML, 5);
        assert_eq!(
            rows,
            vec![
                json!({"title":"First & second","url":"https://example.org/a?q=1&x=2","snippet":"foo bar 中"}),
                json!({"title":"Docs","url":"https://example.net/docs","snippet":"More words"})
            ]
        );
        assert_eq!(parse(HTML, 1), rows[..1]);
        assert!(
            parse(
                "<script><a class='result__a' href='https://example.org'>fake</a></script>",
                5
            )
            .is_empty()
        );
    }

    #[test]
    fn reject_local_or_indirect_urls() {
        for value in [
            "file:///tmp/demo",
            "data:,text",
            "http://localhost/",
            "https://[::1]/",
            "https://192.168.0.1/",
            "https://[::ffff:127.0.0.1]/",
            "https://device.local/",
            "https://user@example.org",
            "/l/?uddg=file%3A%2F%2F%2Ftmp",
            "/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fl%2F%3Fuddg%3Dother",
        ] {
            assert_eq!(result_url(value), None, "{value}");
        }
        for ip in [
            "0.0.0.0",
            "10.0.0.1",
            "127.0.0.1",
            "169.254.3.4",
            "fc00::1",
            "fe80::1",
            "::1",
            "::ffff:10.0.0.1",
        ] {
            assert!(!public(ip.parse().unwrap()));
        }
        assert!(public("8.8.8.8".parse().unwrap()));
    }

    #[test]
    fn normalize_and_limit_by_character() {
        for value in [
            Value::Null,
            json!([]),
            json!({"query":0}),
            json!({"query":" \t "}),
        ] {
            assert!(parameters(&value).is_err());
        }
        for (value, expected) in [
            (json!(0), 5),
            (json!(-3), 1),
            (json!("20"), 10),
            (json!("bad"), 5),
        ] {
            assert_eq!(
                parameters(&json!({"query":"a \n b","max_results":value})).unwrap(),
                ("a b".into(), expected)
            );
        }
        let long = "文".repeat(700);
        assert_eq!(
            parameters(&json!({"query":long}))
                .unwrap()
                .0
                .chars()
                .count(),
            500
        );
        let rows = parse(
            &format!(
                "<a href='https://example.org' class='result__a'>{long}</a><div class='result__snippet'>{long}</div>"
            ),
            1,
        );
        assert_eq!(rows[0]["title"].as_str().unwrap().chars().count(), 300);
        assert_eq!(rows[0]["snippet"].as_str().unwrap().chars().count(), 600);
    }

    #[tokio::test]
    async fn outgoing_form_is_fixed_and_redirects_or_oversize_fail() {
        let invalid = search(json!({"query":" "}));
        fn assert_send(_: &impl Send) {}
        assert_send(&invalid);
        assert!(invalid.await.is_err());
        let (query, _) = parameters(
            &json!({"query":"foo & bar","url":"https://example.org","api_key":"unused"}),
        )
        .unwrap();
        let req = provider_request(&query);
        assert_eq!(req.method(), "POST");
        assert_eq!(req.uri(), "https://html.duckduckgo.com/html/");
        assert!(!req.headers().contains_key("authorization"));
        assert!(!req.headers().contains_key("cookie"));
        assert_eq!(
            to_bytes(req.into_body(), 1024).await.unwrap(),
            "q=foo+%26+bar&kl=wt-wt"
        );
        let redirect = Response::builder()
            .status(302)
            .header("location", "https://example.org")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            page(redirect).await.unwrap_err(),
            "search provider returned HTTP 302"
        );
        for len in [MAX_PAGE, MAX_PAGE + 1] {
            assert_eq!(
                page(Response::new(Body::from(vec![0; len]))).await.is_ok(),
                len <= MAX_PAGE
            );
        }
    }
}
