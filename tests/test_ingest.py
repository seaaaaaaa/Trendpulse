import datetime as dt

import duckdb
import pytest

from trendpulse.ingest.dumps import decode_daily_counts
from trendpulse.ingest.pageviews import _DECODE_SQL


def test_decode_reference():
    assert decode_daily_counts("C1Z1") == {3: 1, 26: 1}
    assert decode_daily_counts("A12[3_7") == {1: 12, 27: 3, 31: 7}
    with pytest.raises(ValueError):
        decode_daily_counts("A")


def test_sql_decoder_matches_reference(tmp_path):
    archive = tmp_path / "month=2024-01" / "lang=en"
    archive.mkdir(parents=True)
    con = duckdb.connect()
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
            ('Film_A', 1, 'desktop', 20, 'A12[3_5'),
            ('Film_A', 1, 'mobile-web', 4, 'C4'),
            ('Other', 2, 'desktop', 1, 'B1')
        ) t(title, page_id, access, monthly_total, daily_counts))
        TO '{archive}/data.parquet' (FORMAT parquet)
    """)
    con.execute("CREATE TABLE entities AS SELECT 'en' AS lang, 1::BIGINT AS page_id")
    rows = con.execute(_DECODE_SQL.format(archive=tmp_path / "month=2024-01", year=2024, month=1)).fetchall()
    got = sorted((r[2], r[3], r[4]) for r in rows)
    assert got == [
        ("desktop", dt.date(2024, 1, 1), 12),
        ("desktop", dt.date(2024, 1, 27), 3),
        ("desktop", dt.date(2024, 1, 31), 5),
        ("mobile-web", dt.date(2024, 1, 3), 4),
    ]  # page 2 is not an entity -> dropped


def test_page_props_parser_keeps_only_wikibase_items():
    from trendpulse.ingest.wikidata import parse_page_props

    lines = [
        b"-- MySQL dump\n",
        b"INSERT INTO `page_props` VALUES (12,'wikibase_item','Q42',NULL),(12,'page_image_free','X.jpg',NULL),"
        b"(99,'wikibase_item','Q1234567',NULL),(7,'defaultsort','Film, The',NULL);\n",
    ]
    df = parse_page_props(lines)
    assert df.rows() == [(12, "Q42"), (99, "Q1234567")]
    # newer dumps: header line, then one tuple per line
    multiline = [
        b"INSERT INTO `page_props` VALUES\n",
        b"(5,'wikibase_item','Q5296',NULL),\n",
        b"(6,'defaultsort','X',NULL),\n",
        b"(7,'wikibase_item','Q395',NULL);\n",
    ]
    assert parse_page_props(multiline).rows() == [(5, "Q5296"), (7, "Q395")]


def test_archive_select_drops_truncated_lines(tmp_path):
    import duckdb

    from trendpulse.ingest.dumps import archive_select

    text = tmp_path / "dump.txt"
    text.write_text(
        "en.wikipedia Parasite_(2019_film) 123 desktop 5 A2C3\n"
        "en.wikipedia File:P_np_np-complete_np-hard.svg\n"  # truncated line as in the May 2020 dump
        "ko.wikipedia 기생충_(영화) 456 mobile-web 7 B7\n"
        "en.wikipedia - null desktop 4 A4\n"
    )
    rows = duckdb.sql(archive_select(text)).fetchall()
    assert rows == [
        ("en", "Parasite_(2019_film)", 123, "desktop", 5, "A2C3"),
        ("ko", "기생충_(영화)", 456, "mobile-web", 7, "B7"),
    ]
