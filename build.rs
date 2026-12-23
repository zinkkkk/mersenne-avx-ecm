use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=FLINT_LIB_DIR");

    // 1. Explicit user override always wins.
    if let Ok(dir) = std::env::var("FLINT_LIB_DIR")
        && !dir.is_empty()
    {
        println!("cargo:rustc-link-search=native={dir}");
        #[cfg(target_os = "linux")]
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        return;
    }

    // 2. Prefer local/source-built or Homebrew FLINT over older system packages.
    for dir in ["/usr/local/lib", "/opt/homebrew/lib"] {
        let p = Path::new(dir);
        if p.join("libflint.so").exists()
            || p.join("libflint.dylib").exists()
            || p.join("libflint.a").exists()
        {
            println!("cargo:rustc-link-search=native={dir}");
            #[cfg(target_os = "linux")]
            println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
            return;
        }
    }

    // 3. Fall back to pkg-config for system-installed FLINT 3.2+.
    if let Ok(lib) = pkg_config::Config::new().atleast_version("3.2").probe("flint") {
        #[cfg(target_os = "linux")]
        for dir in lib.link_paths {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
        #[cfg(not(target_os = "linux"))]
        let _ = lib;
    }
}
