// Embeds build metadata (git describe, target) so `engine --version` is informative.
use std::process::Command;

fn main() {
    let desc = Command::new("git")
        .args(["describe", "--tags", "--always", "--dirty"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=ENGINE_GIT={desc}");
    println!("cargo:rustc-env=ENGINE_TARGET={}", std::env::var("TARGET").unwrap());
}
