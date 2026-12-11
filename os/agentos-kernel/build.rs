fn main() {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("none") {
        println!("cargo:rustc-link-arg=-T{}/linker.ld", dir);
        println!("cargo:rustc-link-arg=--no-pie");
        println!("cargo:rustc-link-arg=--nmagic");
        println!("cargo:rerun-if-changed=linker.ld");
    }
}
