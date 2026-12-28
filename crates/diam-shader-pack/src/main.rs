// diam-ui
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see [https://www.gnu.org/licenses/](https://www.gnu.org/licenses/).

//! CLI entrypoint for `diam-shader-pack`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use diam_shader_pack::{
    build_bundle, build_default_bundle, collect_shaders_from_dir, hex_encode, verify_bundle,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        eprintln!(
            "usage: diam-shader-pack <build --input <dir> --out <file> | build-default --out <file> | verify --bundle <file> [--json]>"
        );
        return ExitCode::from(2);
    };

    let rest = args.get(1..).unwrap_or_default();
    match cmd.as_str() {
        "build" => cmd_build(rest),
        "build-default" => cmd_build_default(rest),
        "verify" => cmd_verify(rest),
        _ => {
            eprintln!("error: unknown subcommand");
            ExitCode::from(2)
        }
    }
}

fn cmd_build_default(args: &[String]) -> ExitCode {
    let Some(out_file) = find_flag_value(args, "--out") else {
        eprintln!("error: missing --out <file>");
        return ExitCode::from(2);
    };
    let bundle = match build_default_bundle() {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(1);
        }
    };
    let out_path = PathBuf::from(&out_file);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = fs::create_dir_all(parent)
    {
        eprintln!("error: failed to create parent directory: {err}");
        return ExitCode::from(3);
    }
    if let Err(err) = fs::write(&out_path, &bundle) {
        eprintln!("error: failed to write output bundle: {err}");
        return ExitCode::from(3);
    }
    println!(
        "OK  packed default SPIR-V 1.6 bundle ({} bytes) -> {out_file}",
        bundle.len()
    );
    ExitCode::SUCCESS
}

fn find_flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            return iter.next().cloned();
        }
    }
    None
}

fn cmd_build(args: &[String]) -> ExitCode {
    let Some(input_dir) = find_flag_value(args, "--input") else {
        eprintln!("error: missing --input <dir>");
        return ExitCode::from(2);
    };
    let Some(out_file) = find_flag_value(args, "--out") else {
        eprintln!("error: missing --out <file>");
        return ExitCode::from(2);
    };

    let inputs = match collect_shaders_from_dir(&PathBuf::from(&input_dir)) {
        Ok(list) => list,
        Err(err) => {
            eprintln!("error: failed to read input directory: {err}");
            return ExitCode::from(3);
        }
    };
    if inputs.is_empty() {
        eprintln!("error: no shader files found in input directory");
        return ExitCode::from(1);
    }

    let bundle = match build_bundle(&inputs) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(1);
        }
    };

    if let Err(err) = fs::write(&out_file, &bundle) {
        eprintln!("error: failed to write output bundle: {err}");
        return ExitCode::from(3);
    }

    let use_color = env::var_os("NO_COLOR").is_none();
    if use_color {
        println!(
            "\x1b[32mOK\x1b[0m  packed {} shader(s) ({} bytes) -> {}",
            inputs.len(),
            bundle.len(),
            out_file
        );
    } else {
        println!(
            "OK  packed {} shader(s) ({} bytes) -> {}",
            inputs.len(),
            bundle.len(),
            out_file
        );
    }
    ExitCode::SUCCESS
}

fn cmd_verify(args: &[String]) -> ExitCode {
    let Some(bundle_path) = find_flag_value(args, "--bundle") else {
        eprintln!("error: missing --bundle <file>");
        return ExitCode::from(2);
    };
    let json = args.iter().any(|a| a == "--json");

    let bytes = match fs::read(&bundle_path) {
        Ok(data) => data,
        Err(err) => {
            eprintln!("error: failed to read bundle: {err}");
            return ExitCode::from(3);
        }
    };

    match verify_bundle(&bytes) {
        Ok(bundle) => {
            let hash_hex = hex_encode(&bundle.header.sha256_payload);
            if json {
                println!(
                    "{{\"valid\":true,\"version\":{},\"entries\":{},\"bytes\":{},\"sha256\":\"{}\"}}",
                    bundle.header.format_version,
                    bundle.header.entry_count,
                    bundle.header.total_len,
                    hash_hex
                );
            } else {
                let use_color = env::var_os("NO_COLOR").is_none();
                let status = if use_color { "\x1b[32mOK\x1b[0m" } else { "OK" };
                println!(
                    "{status}  version={} entries={} bytes={} sha256={hash_hex}",
                    bundle.header.format_version,
                    bundle.header.entry_count,
                    bundle.header.total_len
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            if json {
                println!(
                    "{{\"valid\":false,\"code\":\"{}\",\"message\":\"{}\"}}",
                    err.code(),
                    err.message()
                );
            } else {
                eprintln!("error: {err}");
            }
            ExitCode::from(1)
        }
    }
}