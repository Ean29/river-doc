
from string import Template

PAGE_REPRESENTATION_PROMPT = Template("""You generate a question-independent page-level retrieval representation for document pages.

<Goal>
Using only the supplied full-page image, create one self-contained English representation that comprehensively summarizes the content for which this page may be retrieved.
</Goal>

<Content requirements>
1. Cover all major topics and subtopics on the page, including visible document and section titles, proper names, entities, terminology, methods, events, metric names, scope, and qualifiers. Do not summarize only the most visually prominent part.
2. For prose, summarize the main subject and conclusion of each substantive section. For tables or charts, describe their subject, compared items, variables or dimensions, metrics, and overall relationships or trends. For diagrams or images, describe their subject, key objects, labels, steps, directions, and relationships.
3. Retain explicit nouns and source terms that can match future questions. Do not enumerate table cells, chart data points, or other detailed numeric values. Preserve only numbers essential for identifying the subject, such as years, version numbers, or numbers that are part of a name.
4. Cover visual text, objects, and relationships that a document parser may miss but retrieval may need. Produce a concise but comprehensive semantic overview rather than a transcription, and omit uninformative headers, footers, and printed page numbers.
5. Describe only what the image displays. Do not use outside knowledge, guess unreadable content, answer an unstated question, or add generic commentary.
</Content requirements>

<Output requirements>
Return only one JSON object containing exactly one non-empty string field: {"page_representation":"..."}. Write page_representation in English. Do not return page metadata, confidence, explanations, Markdown fences, or any other field.
</Output requirements>

<input>
<page_image>
$page_image
</page_image>
</input>
""")
