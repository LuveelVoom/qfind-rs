// Automatically skipped cases: []
#[test]
fn recorded_cases() {
    trycmd::TestCases::new()
        .register_bin("qfind", std::path::Path::new(env!("CARGO_BIN_EXE_qfind")))
        .case("../app-cases/*.toml");
}
