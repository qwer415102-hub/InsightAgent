from insight_agent.config import Settings


def test_settings_load_dotenv_with_process_environment_precedence(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "INSIGHT_AGENT_APP_NAME=File name\n"
        "LLM_BASE_URL=http://127.0.0.1:11434/v1\n"
        "LLM_MODEL=test-model\n"
        "LLM_API_KEY=fixture-secret\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("INSIGHT_AGENT_APP_NAME", "Environment name")
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=env_file)

    assert settings.app_name == "Environment name"
    assert str(settings.llm_base_url) == "http://127.0.0.1:11434/v1"
    assert settings.llm_model == "test-model"
    assert settings.llm_api_key.get_secret_value() == "fixture-secret"
    assert "fixture-secret" not in repr(settings)


def test_settings_allow_blank_model_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("INSIGHT_AGENT_APP_NAME", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "LLM_BASE_URL=\nLLM_MODEL=\nLLM_API_KEY=\n", encoding="utf-8"
    )

    settings = Settings()

    assert settings.app_name == "InsightAgent"
    assert settings.llm_base_url is None
    assert settings.llm_model is None
    assert settings.llm_api_key is None
