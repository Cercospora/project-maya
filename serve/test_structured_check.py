"""(local patch) response_format checks of a Chat Completions answer: at its end, and early while it is written.

    python -m unittest serve.test_structured_check -v
"""
import threading
import types
import unittest

from serve.frontend import Event
from serve.server import StructuredCheck, StructuredOutputError, json_prefix_closed, openai_chunks, \
    structured_error_body

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["flag", "description", "script"],
          "properties": {"flag": {"type": "string", "enum": ["none", "nsfw"]},
                         "description": {"type": "string", "maxLength": 40},
                         "script": {"type": "array", "maxItems": 3,
                                    "items": {"type": "object", "required": ["line"],
                                              "properties": {"line": {"type": "string"}, "n": {"type": "integer"}}}}}}


def check(schema=SCHEMA, kind="json_schema"):
    rf = {"type": kind}
    if kind == "json_schema":
        rf["json_schema"] = {"name": "t", "schema": schema}
    return StructuredCheck.of({"response_format": rf})


def early(text, step=1):
    """Feeds `text` a few characters at a time, checking after each piece; the first problem, or None."""
    c = check()
    c.EVERY = 1
    for i in range(0, len(text), step):
        problem = c.early(text[i:i + step])
        if problem:
            return problem
    return None


class PrefixClosed(unittest.TestCase):
    def test_cuts_after_the_last_whole_value(self):
        doc, open_paths = json_prefix_closed('{"a": 1, "b": [true, "x"], "c": "unfinish')
        self.assertEqual(doc, '{"a": 1, "b": [true, "x"]}')
        self.assertEqual(open_paths, {()})

    def test_a_key_without_its_value_is_left_out(self):
        self.assertEqual(json_prefix_closed('{"a": 1, "b":')[0], '{"a": 1}')

    def test_a_number_that_may_go_on_is_left_out(self):
        self.assertEqual(json_prefix_closed('{"a": [1, 23')[0], '{"a": [1]}')

    def test_open_paths(self):
        doc, open_paths = json_prefix_closed('{"s": [{"line": "x"}, {"line": "y", "n": 2')
        self.assertEqual(doc, '{"s": [{"line": "x"}, {"line": "y"}]}')   # (the 2 may go on)
        self.assertEqual(open_paths, {(), ("s",), ("s", 1)})

    def test_nothing_yet(self):
        self.assertIsNone(json_prefix_closed('  '))
        self.assertEqual(json_prefix_closed('{')[0], '{}')

    def test_escaped_quotes_and_keys(self):
        doc, _ = json_prefix_closed('{"a\\"b": "c\\"}d", "e')
        self.assertEqual(doc, '{"a\\"b": "c\\"}d"}')


class Final(unittest.TestCase):
    GOOD = '{"flag": "none", "description": "d", "script": [{"line": "a"}]}'

    def test_a_matching_answer_passes(self):
        self.assertIsNone(check().final(self.GOOD, "stop"))

    def test_the_mail_81_answer_fails(self):
        bad = '{"type": "object", "properties": {"flag": "none", "description": "d", "script": []}, "flag": "none"}'
        self.assertIn("failed the JSON Schema", check().final(bad, "stop"))

    def test_not_json_and_cut_short(self):
        self.assertIn("did not return valid JSON", check().final("{oops", "stop"))
        self.assertIn("incomplete", check().final(self.GOOD, "length"))

    def test_json_object_needs_one_object(self):
        self.assertIsNone(check(kind="json_object").final('{"x": 1}', "stop"))
        self.assertIsNotNone(check(kind="json_object").final('[1]', "stop"))

    def test_an_invalid_schema_is_refused_up_front(self):
        with self.assertRaises(ValueError):
            check({"type": "object", "properties": {"a": {"type": 5}}})


class Early(unittest.TestCase):
    def test_a_good_answer_never_fails_on_the_way(self):
        self.assertIsNone(early('{"flag": "none", "description": "short", "script": [{"line": "a", "n": 1}, '
                                '{"line": "b"}]}'))

    def test_a_wrong_type_fails_as_soon_as_the_value_ends(self):
        problem = early('{"flag": "none", "script": [{"line": 5}, {"line": "more text that is never reached"}]}')
        self.assertIn("/script/0/line", problem)
        self.assertIn("stopped", problem)

    def test_a_value_outside_its_enum(self):
        self.assertIn("/flag", early('{"flag": "maybe", "description": "x"'))

    def test_too_many_items_in_an_open_list(self):
        self.assertIn("/script", early('{"script": [{"line": "a"}, {"line": "b"}, {"line": "c"}, {"line": "d"}'))

    def test_a_forbidden_property_in_an_open_object(self):
        self.assertIn("'type' was unexpected", early('{"flag": "none", "type": "object", "description": "x"'))

    def test_a_complete_object_missing_a_required_field(self):
        self.assertIn("/script/0", early('{"script": [{"n": 1}, {"line": "b"'))

    def test_a_required_field_may_still_come_in_an_open_object(self):
        self.assertIsNone(early('{"script": [{"n": 1, "line": "late"}], "flag": "none"'))

    def test_a_string_being_written_is_not_judged(self):
        self.assertIsNone(early('{"flag": "no'))          # (could still become "none")

    def test_checked_only_every_so_often(self):
        c = check()
        self.assertIsNone(c.early('{"flag": "maybe", '))   # (fewer than EVERY characters yet)
        self.assertIsNotNone(c.problem_so_far())


class Usage(unittest.TestCase):
    """A failed check's error carries the answer's usage (mail #106: a length cut said nothing of what it spent)."""
    DONE = {"finish": "stop", "completion_tokens": 120, "reasoning_tokens": 40, "reused": 7}

    def run_chunks(self, pieces, done, stream=True, after=()):
        """openai_chunks over a fake run: `pieces` of answer text, then `after` (what the engine still wrote once
        cancelled), then its done; the error raised (or None) and the pieces of `after` the run gave out."""
        given = []

        def run():
            for p in pieces:
                yield "event", Event("content", p)
            for p in after:
                given.append(p)
                yield "event", Event("content", p)
            yield "done", done

        req = {"stream": stream, "response_format": {"type": "json_schema", "json_schema": {"name": "t",
                                                                                            "schema": SCHEMA}}}
        svc = types.SimpleNamespace(model="m")
        try:
            for _ in openai_chunks(svc, req, list(range(50)), False, None, 100, threading.Event(), run=run()):
                pass
        except StructuredOutputError as e:
            return e, given
        return None, given

    def test_a_length_cut_says_what_it_spent(self):
        e, _ = self.run_chunks(['{"flag": "none", "description": "d", "script": [{"line": "a"}'],
                               dict(self.DONE, finish="length"))
        self.assertIn("incomplete", str(e))
        self.assertEqual(e.usage, {"prompt_tokens": 50, "completion_tokens": 120, "total_tokens": 170,
                                   "prompt_tokens_details": {"cached_tokens": 7},
                                   "completion_tokens_details": {"reasoning_tokens": 40}})
        # the structured-output standard's v1 error
        body = structured_error_body(e)
        self.assertEqual((body["error"]["reason"], body["error"]["finish_reason"]), ("cut_off", "length"))
        self.assertEqual(body["raw"], '{"flag": "none", "description": "d", "script": [{"line": "a"}')

    def test_a_held_reply_too(self):
        e, _ = self.run_chunks(['{"flag": "none"'], dict(self.DONE, finish="length"), stream=False)
        self.assertEqual(e.usage["completion_tokens"], 120)

    def test_an_early_stop_waits_for_the_engines_count(self):
        bad = '{"flag": "maybe", "description": "' + "x" * 80
        e, given = self.run_chunks([bad], dict(self.DONE, finish="cancel", completion_tokens=33),
                                   after=["more", "text"])
        self.assertIn("/flag", str(e))
        self.assertEqual(given, ["more", "text"])             # (drained to the run's done, its text dropped)
        self.assertEqual(e.usage["completion_tokens"], 33)
        body = structured_error_body(e)
        self.assertEqual((body["error"]["reason"], body["error"]["path"], body["error"]["finish_reason"]),
                         ("schema", "/flag", "check"))
        self.assertTrue(body["raw"].startswith('{"flag": "maybe"'))

    def test_the_error_body(self):
        body = structured_error_body(StructuredOutputError("bad", {"completion_tokens": 3}))
        self.assertEqual(body["error"]["code"], "structured_output_failed")
        self.assertEqual(body["usage"], {"completion_tokens": 3})
        # (the standard: usage is always there, 0s when unknown; raw too, None when unknown)
        bare = structured_error_body(StructuredOutputError("bad"))
        self.assertEqual((bare["usage"]["completion_tokens"], bare["raw"]), (0, None))


if __name__ == "__main__":
    unittest.main()
