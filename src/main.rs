mod cli;
mod models;
mod muse;
mod server;
mod setup;
mod store;
mod ui;
mod uninstall;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = if args.is_empty() {
        ui::run()
    } else {
        cli::run(args)
    };
    std::process::exit(code);
}
