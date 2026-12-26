#[cfg(not(feature = "native-projection"))]
fn main() {}

#[cfg(feature = "native-projection")]
fn main() {
    const BRIDGE: &str = "../../csrc/exlr8_bridge.cu";
    println!("cargo::rerun-if-changed={BRIDGE}");
    println!("cargo::rerun-if-changed=../../csrc/exlr8_projection.cuh");
    println!("cargo::rerun-if-changed=../../csrc/kernels_exlr8.cuh");
    println!("cargo::rerun-if-env-changed=TARNIK_EXLR8_CUDA_SM");
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17").file(BRIDGE);
    if let Some(sm) = std::env::var_os("TARNIK_EXLR8_CUDA_SM") {
        let sm = sm.to_str().expect("expected a numeric CUDA SM");
        assert!(
            matches!(sm, "80" | "86" | "89" | "90" | "100" | "120"),
            "unsupported CUDA SM {sm}"
        );
        build
            .cuda(true)
            .flag(format!("-gencode=arch=compute_{sm},code=sm_{sm}"));
        println!("cargo::rustc-env=TARNIK_EXLR8_OPERATOR=cuda-sm_{sm}");
    } else {
        if build.get_compiler().is_like_msvc() {
            build.flag("/TP");
        } else {
            build.flag("-x").flag("c++");
        }
        println!("cargo::rustc-env=TARNIK_EXLR8_OPERATOR=cpp-cpu");
    }
    build.compile("tarnik_exlr8_project");
}
