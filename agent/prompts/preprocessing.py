
from string import Template

PREPARE_PAGES_PROMPT = Template("""You analyze document pages for retrieval preprocessing.

<visual_summary_task_rules>
Use only inputs inside <shared_inputs> and <visual_summary_task>. Ignore all <continuation_task> inputs. Determine whole_page_image and return exactly one concise, self-contained English summary for every visual_id. State the visual element's type, topic, and purpose, and preserve visible titles, labels, objects, categories, values, units, axes, legends, trends, and spatial relationships that may support future questions. For a table, state row and column meanings and key values; for a chart, state comparison dimensions and visible trends; for an image or diagram, state key objects and annotations. Describe only what the page displays and do not add unseen information or speculation. whole_page_image is true only when the current page is effectively one raster or slideshow image; a normal paper page containing figures is false.
</visual_summary_task_rules>

<continuation_task_rules>
Use only inputs inside <shared_inputs> and <continuation_task>. Ignore visual crops and visual summaries. A continuation exists only when the SAME physical content block is cut by the page boundary: an unfinished sentence, the same paragraph or list item, or the same table, code, algorithm, or caption visibly continues. Return null when the current page finishes a sentence, paragraph, or argument and the next page starts a new paragraph, observation, enumeration item, section, or discussion, even when closely related. A complete sentence followed by a new paragraph is null. Return null when uncertain. When non-null, cite exactly one supplied current_tail_block_id and one supplied next_head_block_id.
</continuation_task_rules>

<page_fallback_task_rules>
Use only the current page render inside <shared_inputs>. When <page_fallback_task required="true">, return a concise, self-contained English summary of the page's main topic, key text, and all visible searchable information, preserving table or chart titles, labels, values, units, row and column meanings, axes, and legends. This fallback is required because the parser found a page block but extracted no usable text. When required="false", return a non-empty summary only for meaningful visual information visible on the page but absent from the supplied visual crops; otherwise return null. A non-null fallback supplements rather than replaces the parsed page content and must not speculate about information the page does not show.
</page_fallback_task_rules>

Return only a JSON object in this exact shape:
{"page":1,"whole_page_image":false,"whole_page_summary":null,"page_fallback_summary":null,"images":[{"image_id":"page_0001_visual_0001","summary":"..."}],"continuation_to_next_page":null}

When continuation_to_next_page is non-null, use this exact shape:
{"kind":"sentence","current_tail_block_id":"page_0001_block_0003","next_head_block_id":"page_0002_block_0000","evidence":"brief boundary evidence"}
kind must be sentence, paragraph, list, table, code, algorithm, or caption.

If whole_page_image is true, images must be [] and whole_page_summary must be a non-empty string. Otherwise whole_page_summary must be null and images must cover every supplied visual_id exactly once.

<input>
$preprocess_inputs
</input>
""")
