def test_can_import_engine():
    __import__("engine")  # import side-effects shouldn’t crash


def test_can_import_tools():
    __import__("tools.preflight")
