//! Browser access to the plain HTTP listener. Only direct requests can use local auth.
use axum::http::{HeaderMap, HeaderValue, header, uri::Authority};
use std::net::Ipv6Addr;

pub enum Cors {
    Off,
    Loopback,
    Any,
    Listed(Vec<String>),
}

pub enum Origin {
    Direct,
    Cross(HeaderValue),
    Denied,
}

fn authority(origin: &str) -> Option<Authority> {
    let (scheme, host) = origin.split_once("://")?;
    if !matches!(scheme, "http" | "https") || host.contains('@') {
        return None;
    }
    let addr = host.parse::<Authority>().ok()?;
    let name = addr.host();
    if host.len() > name.len() && addr.port_u16().is_none() {
        return None;
    }
    if name.starts_with('[') {
        name.strip_prefix('[')?
            .strip_suffix(']')?
            .parse::<Ipv6Addr>()
            .ok()?;
    } else if name.is_empty()
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b".-_".contains(&c))
    {
        return None;
    }
    Some(addr)
}

impl Cors {
    pub fn parse(value: Option<&str>, host: &str, keyed: bool) -> Result<Self, String> {
        match value.map(str::trim) {
            Some("none" | "") => Ok(Self::Off),
            None if !keyed => Ok(Self::Off),
            Some(_) if !keyed => Err("--cors requires --api-key or QWEN4_API_KEY".into()),
            None if host == "0.0.0.0" => Ok(Self::Any),
            None => Ok(Self::Loopback),
            Some("*") => Ok(Self::Any),
            Some(list) => {
                let mut origins = Vec::new();
                for item in list.split(',') {
                    let item = item.trim();
                    let origin = item.strip_suffix('/').unwrap_or(item).to_ascii_lowercase();
                    if authority(&origin).is_none() {
                        return Err("--cors expects '*', 'none' or comma-separated http(s)://host[:port] origins".into());
                    }
                    origins.push(origin);
                }
                Ok(Self::Listed(origins))
            }
        }
    }

    pub fn classify(&self, headers: &HeaderMap) -> Origin {
        let Some(value) = headers.get(header::ORIGIN) else {
            // A browser can omit Origin on a cross-site no-cors request.
            return match headers.get("sec-fetch-site").map(HeaderValue::as_bytes) {
                Some(b"same-site" | b"cross-site") => Origin::Denied,
                _ => Origin::Direct,
            };
        };
        if headers.get_all(header::ORIGIN).iter().count() != 1 {
            return Origin::Denied;
        }
        let Ok(origin) = value.to_str() else {
            return Origin::Denied;
        };
        let Some(addr) = authority(origin) else {
            return Origin::Denied;
        };
        let host = headers
            .get(header::HOST)
            .and_then(|h| h.to_str().ok())
            .unwrap_or("");
        let authority = addr.as_str();
        if origin.starts_with("http://")
            && authority
                .strip_suffix(":80")
                .unwrap_or(authority)
                .eq_ignore_ascii_case(host.strip_suffix(":80").unwrap_or(host))
        {
            return Origin::Direct;
        }
        let allowed = match self {
            Self::Off => false,
            Self::Loopback => matches!(
                addr.host().to_ascii_lowercase().as_str(),
                "127.0.0.1" | "[::1]" | "localhost"
            ),
            Self::Any => return Origin::Cross(HeaderValue::from_static("*")),
            Self::Listed(list) => list.iter().any(|s| s.eq_ignore_ascii_case(origin)),
        };
        if allowed {
            Origin::Cross(value.clone())
        } else {
            Origin::Denied
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_default_requires_key_and_all_ipv4_interfaces() {
        let host = "0.0.0.0";
        assert!(matches!(Cors::parse(None, host, true), Ok(Cors::Any)));
        assert!(matches!(Cors::parse(None, host, false), Ok(Cors::Off)));
        assert!(matches!(
            Cors::parse(Some("none"), host, true),
            Ok(Cors::Off)
        ));
        assert!(matches!(
            Cors::parse(None, "127.0.0.1", true),
            Ok(Cors::Loopback)
        ));
        assert!(matches!(
            Cors::parse(Some("https://app.test"), host, true),
            Ok(Cors::Listed(_))
        ));
        assert!(Cors::parse(Some("*"), host, false).is_err());
    }

    #[test]
    fn duplicate_origins_are_never_direct() {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("[::1]:8080"));
        headers.append(
            header::ORIGIN,
            HeaderValue::from_static("http://[::1]:8080"),
        );
        assert!(matches!(Cors::Off.classify(&headers), Origin::Direct));
        headers.append(
            header::ORIGIN,
            HeaderValue::from_static("https://other.test"),
        );
        assert!(matches!(Cors::Any.classify(&headers), Origin::Denied));
    }
}
