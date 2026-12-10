"""Reading the vote tables and the minutes of a kommunfullmäktige protocol."""

from __future__ import annotations

import unittest

from scripts.kf_votes.parse import ParseError, check_vote, parse_protocol_text
from tests import kf_votes_fixtures as fx

PROPOSITION = "Ja för bifall till kommunstyrelsens förslag. Nej för bifall till yrkandet från Axel Josefson m.fl."


class OldLayoutTests(unittest.TestCase):
    def test_table_rows_totals_and_reference(self) -> None:
        rows = fx.rows({4: "Avstår", 5: "Avstår", 6: "Frånvarande"})
        t = fx.tally(rows)
        text = fx.protocol(
            [fx.paragraph(490, "Göteborgs Stads delårsrapport per augusti 2025", [("Huvudvotering", PROPOSITION, t, 2)])],
            [fx.old_table(2, rows)],
        )
        protocol = parse_protocol_text(text)
        self.assertEqual([table.bilaga for table in protocol.tables], [2])  # bilaga 1 is attendance
        table = protocol.tables[0]
        self.assertEqual(len(table.rows), 81)
        self.assertEqual(table.rows[0].name, "Anna Ahl")
        self.assertEqual(table.rows[2].function, "2:e v Ordf")
        self.assertEqual(table.counts(), {"Ja": 34, "Nej": 44, "Avstår": 2, "Frånvarande": 1})
        self.assertEqual(table.arende, "7")
        reference = protocol.reference(2)
        self.assertEqual(reference.paragraph, "490")
        self.assertEqual(reference.arendenummer, "SLK-2025-00862")
        self.assertEqual(reference.title, "Göteborgs Stads delårsrapport per augusti 2025")
        self.assertEqual(reference.heading, "Huvudvotering")
        self.assertEqual(reference.proposition, PROPOSITION)
        self.assertEqual(reference.outcome, {"Ja": 34, "Nej": 44, "Avstår": 2, "Frånvarande": 1})
        self.assertEqual(check_vote(table, reference), (True, []))

    def test_a_reference_to_another_document_is_not_a_vote(self) -> None:
        rows = fx.rows()
        text = fx.protocol([fx.paragraph(490, "Titel", [("Omröstning", PROPOSITION, fx.tally(rows), 2)])], [fx.old_table(2, rows)])
        # The paragraph mentions "framgår av bilaga 1 till handlingen"; only "röstar framgår av bilaga" counts.
        self.assertEqual([ref.bilaga for ref in parse_protocol_text(text).references], [2])

    def test_wrapped_name(self) -> None:
        rows = fx.rows(wrap_seat=22)
        text = fx.protocol([], [fx.old_table(2, rows, wrap_seat=22)])
        table = parse_protocol_text(text).tables[0]
        self.assertEqual(table.rows[21].name, rows[21][0])
        self.assertEqual(table.rows[21].seat, 22)

    def test_missing_seat_fails(self) -> None:
        rows = fx.rows()
        del rows[10]
        with self.assertRaisesRegex(ParseError, r"missing \[11\]"):
            parse_protocol_text(fx.protocol([], [fx.old_table(2, rows)]))

    def test_unreadable_row_fails(self) -> None:
        text = fx.protocol([], [fx.old_table(2, fx.rows())]).replace("Hassan Ahl", "Hassan Ahl   S   8   Ledamot   Kanske\nx")
        with self.assertRaises(ParseError):
            parse_protocol_text(text)


class NewLayoutTests(unittest.TestCase):
    def test_signed_protocol(self) -> None:
        rows = fx.rows({7: "Frånvarande", 30: "Avstår"})
        t = fx.tally(rows)
        text = fx.protocol(
            [fx.paragraph(398, "Budget 2027", [("Omröstning - Huvudvotering", PROPOSITION, t, 2)], dnr="SLK-2026-01013")],
            [fx.new_table(2, rows)],
            signed=True,
        )
        protocol = parse_protocol_text(text)
        table = protocol.tables[0]
        self.assertEqual(len(table.rows), 81)  # the repeated header and the signature page are not rows
        self.assertEqual(table.totals["Avstår"], 1)
        self.assertEqual(table.rows[1].function, "1:e vice ordförande")
        self.assertEqual(check_vote(table, protocol.reference(2)), (True, []))


class MinutesTests(unittest.TestCase):
    def test_continued_paragraph_keeps_its_votes(self) -> None:
        rows_a, rows_b = fx.rows(), fx.rows({79: "Ja", 80: "Ja", 81: "Ja"})
        votes = [
            ("Omröstning", "Ja för ärendets avgörande idag och Nej för ärendets återremiss.", fx.tally(rows_a), 2),
            ("Omröstning - motförslag i huvudvoteringen", PROPOSITION, fx.tally(rows_b), 3),
        ]
        text = fx.protocol([fx.paragraph(12, "Ett ärende", votes, forts_before=1)], [fx.old_table(2, rows_a), fx.old_table(3, rows_b)])
        refs = {ref.bilaga: ref for ref in parse_protocol_text(text).references}
        self.assertEqual(refs[2].paragraph, "12")
        self.assertEqual(refs[3].paragraph, "12")
        self.assertEqual(refs[3].title, "Ett ärende")
        self.assertTrue(refs[2].proposition.startswith("Ja för ärendets avgörande idag"))
        self.assertEqual(refs[3].heading, "Omröstning - motförslag i huvudvoteringen")
        self.assertEqual(refs[3].proposition, PROPOSITION)

    def test_open_quote_and_number_words(self) -> None:
        rows = fx.rows({4: "Avstår", 5: "Avstår", 6: "Avstår", 7: "Avstår"})
        para = fx.paragraph(5, "Titel", [("Omröstning", PROPOSITION, fx.tally(rows), 2)])
        para = para.replace(f"{PROPOSITION}”", PROPOSITION).replace("4 ledamöter avstår", "Fyra ledamöter avstår")
        protocol = parse_protocol_text(fx.protocol([para], [fx.old_table(2, rows)]))
        reference = protocol.reference(2)
        self.assertEqual(reference.proposition, PROPOSITION)
        self.assertEqual(reference.outcome["Avstår"], 4)
        self.assertTrue(check_vote(protocol.tables[0], reference)[0])


class CheckVoteTests(unittest.TestCase):
    def protocol(self, rows, totals):
        text = fx.protocol(
            [fx.paragraph(5, "Titel", [("Omröstning", PROPOSITION, fx.tally(rows), 2)])],
            [fx.old_table(2, rows, totals=totals)],
        )
        protocol = parse_protocol_text(text)
        return protocol.tables[0], protocol.reference(2)

    def test_totals_typo_accepted_when_rows_agree_with_the_minutes(self) -> None:
        rows = fx.rows({6: "Frånvarande"})
        printed = dict(fx.tally(rows), Avstår=1, Frånvarande=0)  # as in 2025-04-24 bilaga 3
        accepted, notes = check_vote(*self.protocol(rows, printed))
        self.assertTrue(accepted)
        self.assertIn("totals line says", notes[0])

    def test_rows_agreeing_with_nothing_are_excluded(self) -> None:
        rows = fx.rows()
        table, reference = self.protocol(rows, None)
        other = fx.rows({1: "Nej", 2: "Nej", 3: "Nej"})  # as 2024-12-12 bilaga 7: another vote's rows
        wrong = parse_protocol_text(fx.protocol([], [fx.old_table(2, other, totals=fx.tally(rows))])).tables[0]
        accepted, notes = check_vote(wrong, reference)
        self.assertFalse(accepted)
        self.assertIn("agree neither", notes[0])

    def test_no_reference_is_noted(self) -> None:
        rows = fx.rows()
        table = parse_protocol_text(fx.protocol([], [fx.old_table(2, rows)])).tables[0]
        self.assertEqual(check_vote(table, None), (True, ["no reference to this table in the minutes"]))


if __name__ == "__main__":
    unittest.main()
