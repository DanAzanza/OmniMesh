"""
Unit tests for OmniMesh ModelInfo XML surgical merger.
Verifies lossless preservation of comments, CDATA, RPN logic, and existing behavior definitions.
"""

from pathlib import Path
from core.msfs.xml_merger import ModelXMLMerger


SAMPLE_COMPLEX_MSFS_XML = """<?xml version="1.0" encoding="utf-8" ?>
<!-- Copyright (c) Microsoft Corporation. All rights reserved. -->
<ModelInfo version="1.1" guid="{BC935F16-43CD-4046-8EF3-06E44A5940AB}">

    <LODS>
        <!-- Old LOD setup to be replaced -->
        <LOD minSize="100" ModelFile="Old_LOD00.gltf"/>
        <LOD minSize="10" ModelFile="Old_LOD01.gltf"/>
    </LODS>

    <!-- Essential Aircraft Animation Definitions -->
    <Animation name="c_wheel" guid="BC935F16-43CD-4046-8EF3-06E44A5940AB" length="200" type="Sim" typeparam2="c_wheel" typeparam="AutoPlay" />
    <Animation name="elevator_percent" guid="69FCED03-9A10-49A7-AA82-2B79AB5B63E0" length="100" type="Sim" />

    <PartInfo>
        <Name>c_wheel</Name>
        <AnimLength>200</AnimLength>
        <Animation>
            <Parameter>
                <Code>
            (A:GEAR CENTER STEER ANGLE, grads) 0 &gt; if{ (A:GEAR CENTER STEER ANGLE, grads) 0.5 * } els{ (A:GEAR CENTER STEER ANGLE, grads) 0.5 * 200 + }
                </Code>
            </Parameter>
        </Animation>
        <MouseRect>
            <TooltipID>TOOLTIPTEXT_STEER_ANGLE</TooltipID>
        </MouseRect>
    </PartInfo>

    <CompileBehaviors Version="2">
        <Component ID="Gauges" Node="SCREENS">
            <Material>
                <EmissiveFactor>
                    <Parameter>
                        <Code>(A:AMBIENT LIGHT SENSOR, Number) 200 2000 0.005 1 (F:MapRange)</Code>
                    </Parameter>
                    <OverrideBaseEmissive>false</OverrideBaseEmissive>
                </EmissiveFactor>
            </Material>
        </Component>
    </CompileBehaviors>
</ModelInfo>
"""


def test_merge_lods_preserves_comments_and_behaviors():
    tiers = [
        {"min_size": 50.0, "model_file": "New_LOD0.gltf"},
        {"min_size": 25.0, "model_file": "New_LOD1.gltf"},
        {"min_size": 0.5, "model_file": "New_LOD2.gltf"},
    ]

    merged = ModelXMLMerger.merge_lods_into_xml_content(SAMPLE_COMPLEX_MSFS_XML, tiers)

    # 1. Verify new LODs are present
    assert '<LOD minSize="50" ModelFile="New_LOD0.gltf"/>' in merged
    assert '<LOD minSize="25" ModelFile="New_LOD1.gltf"/>' in merged
    assert '<LOD minSize="0.5" ModelFile="New_LOD2.gltf"/>' in merged
    assert "Old_LOD00.gltf" not in merged

    # 2. Verify developer comments are 100% intact
    assert "<!-- Copyright (c) Microsoft Corporation. All rights reserved. -->" in merged
    assert "<!-- Essential Aircraft Animation Definitions -->" in merged

    # 3. Verify RPN Code logic with special XML entities (&gt;, <Code>) is 100% intact
    assert "(A:GEAR CENTER STEER ANGLE, grads) 0 &gt; if{" in merged
    assert "<TooltipID>TOOLTIPTEXT_STEER_ANGLE</TooltipID>" in merged
    assert '<CompileBehaviors Version="2">' in merged
    assert '<Component ID="Gauges" Node="SCREENS">' in merged
    assert "(A:AMBIENT LIGHT SENSOR, Number) 200 2000 0.005 1 (F:MapRange)" in merged


def test_merge_lods_into_xml_without_existing_lods():
    xml_bare = """<?xml version="1.0" encoding="utf-8"?>
<ModelInfo version="1.1">
    <Animation name="prop_anim" guid="E8A94AB5-CBBD-4978-862B-4D78D9FF3E25" length="100" />
</ModelInfo>
"""
    tiers = [{"min_size": 30.0, "model_file": "Aircraft_LOD0.gltf"}]
    merged = ModelXMLMerger.merge_lods_into_xml_content(xml_bare, tiers)

    assert '<LOD minSize="30" ModelFile="Aircraft_LOD0.gltf"/>' in merged
    assert '<Animation name="prop_anim"' in merged


def test_merge_lods_file_atomic(tmp_path: Path):
    target = tmp_path / "test_model.xml"
    target.write_text(SAMPLE_COMPLEX_MSFS_XML, encoding="utf-8")

    tiers = [{"min_size": 40.0, "model_file": "Test_LOD0.gltf"}]
    success = ModelXMLMerger.merge_lods_file(target, tiers)

    assert success is True
    content = target.read_text(encoding="utf-8")
    assert '<LOD minSize="40" ModelFile="Test_LOD0.gltf"/>' in content
    assert "c_wheel" in content
    assert len(list(tmp_path.glob("test_model.xml.bak_*"))) == 1


def test_merge_self_closing_lods_and_xml_escaping():
    xml_self_close = '<ModelInfo version="1.1"><LODS /></ModelInfo>'
    tiers = [{"min_size": 25.0, "model_file": 'Plane"A&B.gltf'}]
    merged = ModelXMLMerger.merge_lods_into_xml_content(xml_self_close, tiers)

    assert "<LODS />" not in merged
    assert 'ModelFile="Plane&quot;A&amp;B.gltf"' in merged


def test_merge_lods_file_raises_export_error_on_write_failure(tmp_path: Path, monkeypatch):
    import pytest
    from core.exceptions import ExportPipelineError
    import core.msfs.xml_merger as merger_mod

    target = tmp_path / "fail_model.xml"
    target.write_text(SAMPLE_COMPLEX_MSFS_XML, encoding="utf-8")

    def _boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(merger_mod, "atomic_write_bytes", _boom)
    with pytest.raises(ExportPipelineError):
        ModelXMLMerger.merge_lods_file(target, [{"min_size": 10.0, "model_file": "A.gltf"}])


def test_merge_lods_ignores_comments_cdata_validates_inputs_and_preserves_utf16(tmp_path: Path, monkeypatch):
    import pytest
    from core.exceptions import ExportPipelineError

    commented_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!-- <ModelInfo><LODS><LOD minSize="99" ModelFile="Ghost.gltf"/></LODS></ModelInfo> -->\n'
        '<ModelInfo version="1.1">\n'
        '    <CompileBehaviors><![CDATA[<LODS><LOD minSize="88" ModelFile="Fake.gltf"/></LODS>]]></CompileBehaviors>\n'
        "    <LODS>\n"
        '        <LOD minSize="50" ModelFile="Real_LOD0.gltf"/>\n'
        "    </LODS>\n"
        "</ModelInfo>\n"
    )
    merged = ModelXMLMerger.merge_lods_into_xml_content(
        commented_xml, [{"min_size": 40.0, "filename": "Shipped_LOD0.gltf"}]
    )
    assert 'ModelFile="Ghost.gltf"' in merged  # comment kept intact
    assert 'ModelFile="Fake.gltf"' in merged  # CDATA kept intact
    assert 'ModelFile="Shipped_LOD0.gltf"' in merged
    assert 'ModelFile="Real_LOD0.gltf"' not in merged

    for bad_tier in (
        [{"min_size": float("nan"), "model_file": "A.gltf"}],
        [{"min_size": -1.0, "model_file": "A.gltf"}],
        [{"min_size": 10.0, "model_file": ""}],
    ):
        with pytest.raises(ValueError):
            ModelXMLMerger.format_lods_block(bad_tier)

    # UTF-16 LE BOM roundtrip
    utf16_target = tmp_path / "model_utf16.xml"
    utf16_target.write_bytes(b"\xff\xfe" + "<ModelInfo><LODS/></ModelInfo>".encode("utf-16-le"))
    assert ModelXMLMerger.merge_lods_file(utf16_target, [{"min_size": 12.0, "model_file": "U16.gltf"}])
    raw_bytes = utf16_target.read_bytes()
    assert raw_bytes.startswith(b"\xff\xfe")
    assert 'ModelFile="U16.gltf"' in raw_bytes[2:].decode("utf-16-le")

    # Unreadable existing XML fails closed rather than wiping content
    def _deny_read(*_args, **_kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "read_text", _deny_read)
    with pytest.raises(ExportPipelineError):
        ModelXMLMerger.merge_lods_file(utf16_target, [{"min_size": 12.0, "model_file": "U16.gltf"}])
