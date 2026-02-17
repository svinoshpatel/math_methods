{
  description = "Rust development environment";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, rust-overlay, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        overlays = [ (import rust-overlay) ];
        pkgs = import nixpkgs {
          inherit system overlays;
        };
		pythonEnv = pkgs.python311.withPackages (ps: [
			ps.numpy
		]);
      in
      {
        devShells.default = pkgs.mkShell {
			packages = [ pythonEnv ];
          buildInputs = with pkgs; [
            rust-bin.stable.latest.default
            rust-analyzer
            pkg-config
            openssl
			fontconfig
          ];

          shellHook = ''
		  	exec fish
            export RUST_BACKTRACE=1
          '';
        };
      }
    );
}

