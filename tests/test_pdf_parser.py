from docling_core.types.doc import DocItemLabel, DoclingDocument, TableCell, TableData
from src.services.pdf_parser import _sections


def _table(rows: list[list[str]]) -> TableData:
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
            column_header=r == 0,
        )
        for r, row in enumerate(rows)
        for c, text in enumerate(row)
    ]
    return TableData(num_rows=len(rows), num_cols=len(rows[0]), table_cells=cells)


def test_groups_text_under_headings_and_keeps_tables_as_markdown():
    doc = DoclingDocument(name="t")
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="Preprint. Under review.")
    doc.add_text(label=DocItemLabel.TEXT, text="A Paper Title")
    doc.add_heading(text="1 Method")
    doc.add_text(label=DocItemLabel.TEXT, text="We do X.")
    doc.add_table(data=_table([["Model", "F1"], ["BERT", "93.2"]]))
    doc.add_text(label=DocItemLabel.PAGE_FOOTER, text="3")

    sections = _sections(doc)

    assert [s.title for s in sections] == ["", "1 Method"]
    assert sections[0].text == "A Paper Title"
    assert sections[1].text.startswith("We do X.\n\n| Model")
    assert "93.2" in sections[1].text


def test_drops_page_furniture_and_empty_sections():
    doc = DoclingDocument(name="t")
    doc.add_heading(text="3 Method")
    doc.add_heading(text="3.1 Setup")
    doc.add_text(label=DocItemLabel.TEXT, text="Details.")
    doc.add_text(label=DocItemLabel.PAGE_FOOTER, text="7")

    assert [(s.title, s.text) for s in _sections(doc)] == [("3.1 Setup", "Details.")]
