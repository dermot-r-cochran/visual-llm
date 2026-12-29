# visual-llm

**HIDL — Hierarchical Image Description Language.** A structured annotation
system that turns images into compact, consistent, hierarchical JSON, so that
very large photo sets can be scanned, clustered and sampled without opening
every frame.

HIDL acts as an intermediate layer between raw images and decisions. It is
designed for datasets of 10k–100k images.

---

## The problem it solves

A vision model given a free-text prompt will describe the same photograph
differently on Tuesday than it did on Monday, and differently again from the
photograph beside it. That is fine for one image and useless for fifty
thousand, where the only useful questions are comparative:

- which of these are the same scene?
- which is the best of a near-identical burst?
- which two hundred should a human actually look at?

Free-text captions cannot answer those, because nothing lines up. HIDL fixes
the shape of the answer first — a controlled vocabulary and a fixed schema — so
annotations are comparable across images and across runs. That comparability is
what makes semantic clustering and coreset-style subset selection possible.

## What HIDL is, and is not

**It is** a schema, a controlled vocabulary, and a thin annotator that drives a
vision backend and parses the result into typed objects.

**It is not** a vision model, a labelling GUI, an image store, or a clustering
library. It produces the representation those things consume.

---

## Four levels

Annotation is layered, so cost scales with how much detail is actually needed.
L0 is cheap enough to run across an entire archive; L3 is for the shortlist.

| Level | Holds | Use | Proved by |
|---|---|---|---|
| **L0** | `scene`, `subjects`, `signals` | one-line abstraction — bulk scanning | `tests/test_schema.py::TestL0::test_to_dict_keys` |
| **L1** | subjects with counts | structured summary — grouping and filtering | `tests/test_schema.py::TestL1::test_to_dict_structure`, `::TestHIDLAnnotationDeserialisation::test_count_defaults_to_one` |
| **L2** | objects with attributes, and relations between them | detail — separating similar frames | `tests/test_schema.py::TestL2::test_objects_serialised`, `::TestL2::test_relation_serialised` |
| **L3** | `ambiguity`, `composition`, `uniqueness` | refinement — choosing between near-duplicates | `tests/test_schema.py::TestL3::test_to_dict` |

L2 and L3 are optional, so a partial annotation is still a valid annotation
(`tests/test_schema.py::TestHIDLAnnotationDeserialisation::test_l2_none_explicitly`,
`::TestHIDLAnnotationSerialisation::test_fast_scan_keys`).

## Three modes

Modes select which levels are generated:

| Mode | Produces | Proved by |
|---|---|---|
| `fast-scan` *(default)* | L0 + L1 | `tests/test_prompts.py::TestBuildSystemPrompt::test_fast_scan_excludes_l2_l3`; the default by `tests/test_annotator.py::TestAnnotatorModeResolution::test_no_mode_defaults_fast_scan` |
| `detailed` | L0 + L1 + L2 | `tests/test_prompts.py::TestBuildSystemPrompt::test_detailed_includes_l2`, `::TestBuildSystemPrompt::test_detailed_excludes_l3` |
| `refinement` | L0 + L1 + L2 + L3 | `tests/test_prompts.py::TestBuildSystemPrompt::test_refinement_includes_l2_and_l3` |

A mode can be passed explicitly, or **inferred from a free-text instruction** —
`"annotate in detailed mode"` resolves to `detailed` by keyword. This lets an
agent drive the annotator in natural language without threading a mode argument
through every call. (`tests/test_annotator.py::TestAnnotatorModeResolution::test_explicit_enum_mode`
and `::TestAnnotatorModeResolution::test_instruction_infers_detailed`;
`tests/test_modes.py::TestInferMode::test_refinement_takes_priority_over_detailed`.)
A keyword matches as a whole word, never inside a longer one, so
`"scan carefully"` stays `fast-scan` although "carefully" contains "full"
(`tests/test_modes.py::TestInferModeWholeWords::test_keyword_inside_a_longer_word_does_not_match`;
the forms that do match, word by word,
`::TestInferModeWholeWords::test_each_detailed_word_and_its_listed_forms_match`,
`::TestInferModeWholeWords::test_each_refinement_word_and_its_listed_forms_match`).

---

## Quick start

```bash
pip install -e ".[openai]"
```

To depend on a release from another project, pin its tag:

```bash
pip install "visual-llm[openai] @ git+https://github.com/dermot-r-cochran/visual-llm@v0.1.0"
```

or, in that project's `pyproject.toml`:

```toml
dependencies = ["visual-llm[openai] @ git+https://github.com/dermot-r-cochran/visual-llm@v0.1.0"]
```

The tag shown, `v0.1.0`, is the first release, tagged on 18 November 2026. To depend on a commit that has no tag, put its SHA in place of `v0.1.0`.

The `[openai]` extra brings the reference backend; leave it off for the zero-dependency core.

```python
from hidl import HIDLAnnotator, AnnotationMode
from hidl.backends import OpenAIVisionBackend

backend   = OpenAIVisionBackend(api_key="sk-...")
annotator = HIDLAnnotator(backend)

annotation = annotator.annotate("image.jpg", image_id="IMG_0001")
print(annotation.to_json())
```

Images may be given as a path, as raw `bytes`, or as an HTTPS URL
(`tests/test_backends.py::TestEncodeImage::test_str_path_is_read_and_encoded`,
`::TestEncodeImage::test_bytes_are_base64`,
`::TestEncodeImage::test_https_url_passes_through`; the MIME type a file or
`bytes` is sent with comes from its magic bytes,
`::TestDetectMime::test_known_magic_bytes`).

### Batches

```python
images = [("IMG_0001", "a.jpg"), ("IMG_0002", "b.jpg")]   # (image_id, source) pairs
batch = annotator.annotate_batch(images, mode=AnnotationMode.FAST_SCAN)
for failure in batch.failures:                            # index, image_id, error
    print(failure.index, failure.image_id, failure.error)
annotations = batch.results
```

`annotate_batch` returns a `BatchResult`: `results` holds the annotations
that parsed, in input order
(`tests/test_annotator.py::TestAnnotatorBatch::test_batch_returns_list`,
`::TestAnnotatorBatch::test_batch_preserves_order`), and `failures` holds one
`BatchFailure` (the image's index in the input, its `image_id`, and the
parser's message) for each reply that was refused. One bad reply does not
cost the rest of the batch
(`::TestAnnotatorBatch::test_bad_reply_in_the_middle_keeps_the_others`,
`::TestAnnotatorBatch::test_all_bad_replies_are_all_recorded`). Only the
parser's `ValueError` is caught: an unknown mode raises before any image is
sent, and a backend error still propagates
(`::TestAnnotatorBatch::test_unknown_mode_raises_before_any_call`,
`::TestAnnotatorBatch::test_backend_error_is_not_swallowed`).

Each result carries the caller's `image_id`, never the `id` the model wrote,
so a model that echoes the prompt's example id cannot give a whole batch one
id (`::TestAnnotatorBatch::test_echoed_example_id_does_not_relabel_the_batch`;
for one image, `::TestAnnotatorOutput::test_image_id_override`).

To keep the results past the session, `write_jsonl` writes them one
annotation per line and `load_jsonl` reads them back as the same objects
(`tests/test_jsonl.py::TestJsonlRoundTrip::test_load_returns_what_was_written`,
`::TestJsonlRoundTrip::test_one_annotation_per_line`). A line that is not an
annotation raises a `ValueError` naming its line number
(`::TestJsonlMalformed::test_line_that_is_not_json_names_its_line`,
`::TestJsonlMalformed::test_line_missing_a_level_names_its_line`):

```python
from hidl import load_jsonl, write_jsonl

write_jsonl(batch.results, "batch.jsonl")
annotations = load_jsonl("batch.jsonl")
```

### What the parser rejects

A reply is parsed from the JSON in the model's text, with or without markdown
fences or surrounding prose
(`tests/test_parser.py::TestExtractJson::test_json_with_markdown_fence`,
`::TestExtractJson::test_json_surrounded_by_prose`). A fenced block that is
JSON but not an object (a string, a number, `null`, a list) is not taken for
the annotation; the reply is refused with a `ValueError` unless an object can
still be found in it
(`::TestExtractJson::test_fenced_json_that_is_not_an_object_is_not_returned`,
`::TestExtractJson::test_fenced_non_object_falls_through_to_brace_scan`,
`::TestParseHidlResponse::test_fenced_non_object_raises_value_error_not_attribute_error`;
in a batch, `tests/test_annotator.py::TestAnnotatorBatch::test_fenced_non_object_reply_keeps_the_others`).
A reply whose fields
have the wrong shape for the schema is refused with a `ValueError` that names
the field, never accepted as a mangled annotation: a string where a list
belongs is not split into letters, a list or `null` where a label belongs is
not carried into canonicalisation, a level that is not an object is not read
(`tests/test_schema.py::TestHIDLAnnotationTypes::test_string_where_list_belongs_is_not_split_into_letters`,
`::TestHIDLAnnotationTypes::test_list_where_label_belongs_is_rejected`,
`::TestHIDLAnnotationTypes::test_level_must_be_an_object`;
end to end, `tests/test_annotator.py::TestAnnotatorOutput::test_mistyped_reply_raises_value_error_before_canonicalisation`).
Every well-formed annotation passes, and parsing its own `to_json()` gives it
back unchanged
(`tests/test_schema.py::TestHIDLAnnotationTypes::test_well_typed_annotation_round_trips_to_itself`).

### Canonicalisation

`HIDLAnnotator(backend, canonicalize=True)` is the default. It normalises L0 and
L1 fields against the controlled vocabulary after parsing, which is what makes
two annotations of the same scene actually compare equal. Turn it off only if
the backend's raw labels are wanted.
(`tests/test_annotator.py::TestAnnotatorCanonicalization::test_alias_canonicalised`,
`::TestAnnotatorCanonicalization::test_canonicalize_false_preserves_aliases`,
`::TestAnnotatorCanonicalization::test_alias_replies_share_l0_key`.)

The label lists the prompt shows the model are the same ones the
canonicaliser knows, list for list
(`tests/test_prompts.py::TestPromptVocabulary::test_scene_labels_match`,
`::TestPromptVocabulary::test_subject_labels_match`,
`::TestPromptVocabulary::test_signal_labels_match`,
`::TestPromptVocabulary::test_attribute_labels_match`,
`::TestPromptVocabulary::test_relation_predicates_match`,
`::TestPromptVocabulary::test_l2_section_predicates_match`).

`HIDLAnnotation.l0_key()` gives `(scene, subjects, signals)` with the lists
de-duplicated and sorted, so annotations can be grouped by their L0 summary
(`tests/test_schema.py::TestHIDLAnnotationL0Key::test_key_ignores_order_and_repeats`,
`::TestHIDLAnnotationL0Key::test_key_leaves_annotation_unchanged`):

```python
groups = {}
for ann in annotations:
    groups.setdefault(ann.l0_key(), []).append(ann)
```

---

## Backends

`VisionBackend` is a small abstract base class — implement `call()` and any
vision model can drive HIDL. `OpenAIVisionBackend` ships as the reference
implementation; `openai` is an **optional** dependency and the core library has
none. (The suite drives the annotator through its own `VisionBackend`, as in
`tests/test_annotator.py::TestAnnotatorOutput::test_l0_fields`.
`OpenAIVisionBackend` is tested against a stub `openai` module that records
the request it would have sent, never a live model:
`tests/test_backends.py::TestOpenAIVisionBackendCall::test_url_image_is_sent_as_url`,
`::TestOpenAIVisionBackendCall::test_bytes_image_is_sent_as_data_uri_with_mime`,
`::TestOpenAIVisionBackendConstruction::test_missing_package_raises_import_error`.
`.github/scripts/check_docs.py` fails if `pyproject.toml` gains a runtime
dependency or loses the `openai` extra.)

Every capability row or claim above names the test that proves it (file and
test name), or says it has no test yet (the README-proof convention, 10 October
2026). `.github/scripts/check_docs.py`, run in CI, also fails if a cited test
does not exist, a relative link resolves to nothing, a Markdown file has a
second front-matter block, or the four levels, three modes and the fields the
levels table names stop matching `hidl/schema.py` and `hidl/modes.py`.

---

## Development

```bash
pip install -e ".[dev]"
pytest
```

Requires Python 3.11+.

## Status

Research prototype. The schema, vocabulary and mode inference are settled and
covered by tests; the backend roster is deliberately thin. Development has been
frozen since 29 December 2026: only fixes for real defects are planned.

On 17 November 2026 HIDL, run through a Gemini backend kept outside this repository, was trialled as a photo shortlist: it found 7 of 41 known keeps in its top 10%, against 6 for a code-only baseline (the sharpest frame of each burst).
The difference was within chance (bootstrap 95% interval −4 to +6), so the visual-LLM route did not beat the code-only baseline.

## Related

- [dermot-cochran-photography](https://github.com/dermot-r-cochran/dermot-cochran-photography) is the author's own photo set; HIDL reads no frame from it and it carries no annotation from HIDL.
- How this and the author's other public repositories relate is kept in one map: [RELATED-REPOSITORIES.md](https://github.com/dermot-r-cochran/star-rangers/blob/main/RELATED-REPOSITORIES.md).

## Licence

MIT — see [LICENSE](LICENSE).
