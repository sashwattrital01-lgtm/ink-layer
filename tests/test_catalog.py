import engine


def test_catalog_contract_and_working_controls():
    catalog = engine.catalog()
    assert set(catalog) == {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    assert catalog["source_url"].startswith("https://")
    assert catalog["methods"]
    controls = {control["key"]: control for control in catalog["controls"]}
    assert set(controls) == {"model", "confidence", "reference_class"}
    assert controls["model"]["default"] == "mlp"
    assert controls["confidence"]["default"] == 0.5
    assert controls["reference_class"]["default"] == "all"
    for control in controls.values():
        assert control["default"] is not None
        assert control["type"] in {"select", "range"}
