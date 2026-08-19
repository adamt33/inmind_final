"""Build CoursePilot's untouched final retrieval holdout without retrieval calls.

The questions and reference material in this module were authored by inspecting
only the frozen Corpus v2 canonical units.  The builder never imports a vector
store, an embedding client, or an external model client.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CORPUS_MANIFEST = ROOT / "evaluation/results/coursepilot_corpus_v2_manifest.json"
EXTRACTED_DIR = ROOT / "data/corpus_v2_staging/extracted"
HISTORICAL_BENCHMARK = (
    ROOT / "evaluation/datasets/coursepilot_corpus_v2_corrected_development_v1.json"
)
DATASET_PATH = (
    ROOT / "evaluation/datasets/coursepilot_retrieval_final_holdout_v1.json"
)
VALIDATION_PATH = (
    ROOT / "evaluation/results/coursepilot_retrieval_final_holdout_v1_validation.json"
)
FREEZE_PATH = (
    ROOT / "evaluation/results/coursepilot_retrieval_final_holdout_v1_freeze.json"
)

SCHEMA_VERSION = "coursepilot-retrieval-final-holdout-v1"
CORPUS_MANIFEST_SHA256 = (
    "51b5fc84da9fbcadbf4d31d022801c771ae9bee8c4ee59498e16eb27ffbaa598"
)

COURSE_ALIASES = {
    "Arabic Narrative Elements": "Arabic Narrative Elements",
    "Computer Programming": "Computer Programming",
    "Data structures": "Data Structures",
    "Database": "Database Systems",
    "Database Systems": "Database Systems",
    "Deep learning": "Deep Learning",
    "Deep Learning": "Deep Learning",
    "Electronics": "Electronics",
    "LLMs": "Large Language Models",
    "Large Language Models": "Large Language Models",
    "Machine Learning": "Machine Learning",
    "Networks": "Networks",
    "Signals and Systems": "Signals and Systems",
    "software engineering": "Software Engineering",
    "Software Engineering": "Software Engineering",
}

EXPECTED_COURSES = tuple(
    sorted(
        {
            "Arabic Narrative Elements",
            "Computer Programming",
            "Data Structures",
            "Database Systems",
            "Deep Learning",
            "Electronics",
            "Large Language Models",
            "Machine Learning",
            "Networks",
            "Signals and Systems",
            "Software Engineering",
        }
    )
)

VISUALLY_INSPECTED_UNITS = {
    ("cp2-5b8d0a8e-3bd5-5d63-8676-a98c608d0f22", 42): "Pooling matrix, formula, parameters, and result are legible.",
    ("cp2-24f57266-4442-53b8-b270-adc5f9752bd3", 22): "XAI method/scope/dependency table is legible.",
    ("cp2-581d7a40-c302-5cb8-b2c6-6f66070dde82", 5): "Ideal op-amp diagram and property list are legible.",
    ("cp2-968733c0-c83d-5268-b72d-97da985b46de", 5): "Half-wave waveform, model, and PIV rule are legible.",
    ("cp2-968733c0-c83d-5268-b72d-97da985b46de", 8): "Full-wave conduction statements and polarity are legible.",
    ("cp2-c2858510-66a1-54fe-a089-7633622dd33f", 21): "CMOS pull-up/pull-down logic states are legible.",
    ("cp2-b390b053-1803-5acb-9f84-86d1fab885cb", 6): "DHCP flow diagram and assigned values are legible.",
    ("cp2-184c62d0-01e7-54ea-a5c3-e535a9c80798", 25): "Subnet boundary diagram, mask, and /22 label are legible.",
    ("cp2-72f8810a-ef94-5251-bd95-9860f065eb1f", 5): "Impulse sifting equation and proof are legible.",
    ("cp2-db82e193-0e30-5e12-9fbf-d4cef8ac48bb", 8): "Sampling condition and Nyquist-rate label are legible.",
    ("cp2-af12c7f8-1465-500d-be35-0db4bd86a6f2", 5): "V-model development/test pairings are legible.",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def E(document_id: str, unit_number: int) -> tuple[str, int]:
    return document_id, unit_number


def C(
    query_id: str,
    question: str,
    primary_course: str,
    difficulty: str,
    source_scope: str,
    evidence_units: list[tuple[str, int]],
    facts: list[str],
    fact_sources: list[list[int]],
    answer: str,
    *,
    visual: bool = False,
    language: str = "english",
    question_type: str = "conceptual",
    notes: str,
) -> dict[str, Any]:
    return {
        "query_id": query_id,
        "question": question,
        "primary_course": primary_course,
        "difficulty": difficulty,
        "source_scope": source_scope,
        "evidence_units": evidence_units,
        "required_facts": facts,
        "fact_sources": fact_sources,
        "reference_answer": answer,
        "visual_dependency": visual,
        "language": language,
        "question_type": question_type,
        "verification_notes": notes,
    }


# These definitions are deliberately static.  They are new questions, written
# before the final retriever is run, and are not generated from retrieval output.
CASES = [
    # Arabic Narrative Elements: four single-source and one within-course case.
    C(
        "CPRH1-AR-01",
        "ما المراحل الخمس التي تنتقل عبرها الحبكة من تقديم الرواية إلى خاتمتها؟",
        "Arabic Narrative Elements", "easy", "single_source",
        [E("cp2-60c77206-a7ef-5ddd-afa1-a82fb6c4e9c6", 1)],
        ["تتكون الحبكة من العرض، والحدث الصاعد، والذروة، والحدث النازل، والحل أو الخاتمة."],
        [[0]],
        "تبدأ الحبكة بالعرض، ثم الحدث الصاعد، فالذروة، فالحدث النازل، وتنتهي بالحل أو الخاتمة.",
        language="arabic", question_type="direct",
        notes="The five plot stages are enumerated in the plot section of the canonical DOCX unit.",
    ),
    C(
        "CPRH1-AR-02",
        "كيف يختلف الراوي عن المؤلف الحقيقي في النص القصصي؟",
        "Arabic Narrative Elements", "medium", "single_source",
        [E("cp2-a7def064-f58f-5df0-b3c5-50e5c141a1ba", 1)],
        ["الراوي قناع أو صوت تخييلي يفوضه الكاتب ليتولى عملية القص، وليس هو المؤلف الحقيقي نفسه."],
        [[0]],
        "الراوي صوت تخييلي أو قناع ينشئه المؤلف ليروي الحكاية؛ لذلك فإن الأنا الظاهرة في السرد هي أنا الراوي لا أنا الكاتب الحقيقي.",
        language="arabic", question_type="paraphrased",
        notes="The narrator section explicitly distinguishes the fictional narrator from the author.",
    ),
    C(
        "CPRH1-AR-03",
        "على أي دعامتين أساسيتين يقوم الحكي؟",
        "Arabic Narrative Elements", "easy", "single_source",
        [E("cp2-80e8c832-9abc-586d-957c-8aea778f04e3", 1)],
        ["يقوم الحكي على وجود قصة تضم أحداثا، وعلى تعيين الطريقة التي تحكى بها القصة وهي السرد."],
        [[0]],
        "يقوم الحكي على قصة تتضمن أحداثا، وعلى طريقة مخصوصة لحكاية تلك القصة تسمى السرد.",
        language="arabic", question_type="direct",
        notes="Both foundations are stated together under the definition of narration.",
    ),
    C(
        "CPRH1-AR-04",
        "In the Arabic narrative lecture, how do external, internal, and zero focalization differ in the narrator's access to a character?",
        "Arabic Narrative Elements", "hard", "single_source",
        [E("cp2-60c77206-a7ef-5ddd-afa1-a82fb6c4e9c6", 1)],
        [
            "External focalization gives the narrator less knowledge than the character and withholds interior explanation.",
            "Internal focalization restricts narration to what the focal character knows, sees, hears, or understands.",
            "Zero focalization gives the narrator unrestricted knowledge of the character's thoughts, feelings, past, present, and future.",
        ],
        [[0], [0], [0]],
        "External focalization stays outside and knows less than the character; internal focalization is limited to that character's perception; zero focalization is unrestricted or omniscient.",
        question_type="technical",
        notes="English-over-Arabic case; all three focalization definitions appear in the same Arabic source unit.",
    ),
    C(
        "CPRH1-AR-M01",
        "كيف يسهم كل من الشخصية الرئيسية والحبكة في دفع أحداث الرواية إلى الأمام؟",
        "Arabic Narrative Elements", "medium", "within_course_multi_document",
        [E("cp2-a7def064-f58f-5df0-b3c5-50e5c141a1ba", 1), E("cp2-60c77206-a7ef-5ddd-afa1-a82fb6c4e9c6", 1)],
        [
            "الشخصية الرئيسية هي المحور الذي تدور حوله الأحداث وتسند إليها وظائف لا تسند إلى الشخصيات الأخرى.",
            "الحبكة تنظم الأحداث المتفرقة وتحولها إلى حكاية متكاملة تتحرك عبر الصعود والذروة ثم الحل.",
        ],
        [[0], [1]],
        "تحرك الشخصية الرئيسية الحدث بوصفها محوره وصاحبة الوظائف الأساسية، بينما تنظم الحبكة هذه الأحداث في مسار مترابط يبدأ بالتقديم ويتطور إلى الذروة ثم الحل.",
        language="arabic", question_type="synthesis",
        notes="Requires direct support from the character document and the separate plot document.",
    ),

    # Computer Programming.
    C(
        "CPRH1-CP-01", "Why does a Java ArrayList need a wrapper object to hold a primitive value?",
        "Computer Programming", "easy", "single_source",
        [E("cp2-599339d8-185a-5d62-b288-4e1b3459d3ff", 7)],
        ["ArrayList stores object references, so a primitive value must be represented by its appropriate wrapper class."],
        [[0]], "An ArrayList stores references to objects rather than primitive values directly, so a primitive must be wrapped in the corresponding wrapper object.",
        question_type="direct", notes="Slide 7 states both the object-reference behavior and wrapper requirement.",
    ),
    C(
        "CPRH1-CP-02", "How do method overloading and method overriding differ in Java?",
        "Computer Programming", "medium", "single_source",
        [E("cp2-83cd7461-2166-5f1b-a1e4-57dfd1917f93", 15)],
        [
            "Overloading defines same-named methods with different signatures in one class.",
            "Overriding defines a child-class method with the same signature as a parent-class method.",
        ],
        [[0], [0]], "Overloading changes the parameter signature among same-named methods in one class; overriding replaces inherited behavior using the same signature in a child class.",
        question_type="paraphrased", notes="Slide 15 directly contrasts the location, signatures, and purposes.",
    ),
    C(
        "CPRH1-CP-03", "Which two Java classes does the lecture combine to write convenient text output, and what does each contribute?",
        "Computer Programming", "easy", "single_source",
        [E("cp2-ec2e36af-4ef8-54f6-85a1-9e483380f03e", 3)],
        ["FileWriter represents the text output file with minimal manipulation support.", "PrintStream supplies print and println methods."],
        [[0], [0]], "FileWriter represents the output file, while PrintStream provides the convenient print and println operations used to write values.",
        question_type="technical", notes="Both responsibilities are listed on the text-file writing slide.",
    ),
    C(
        "CPRH1-CP-04", "Why does Java reject multiple class inheritance, and which language mechanism supplies much of the same flexibility?",
        "Computer Programming", "hard", "single_source",
        [E("cp2-83cd7461-2166-5f1b-a1e4-57dfd1917f93", 11)],
        ["Multiple inheritance can create collisions such as the same variable name in two parents.", "Java permits one parent class and uses interfaces to provide aspects of multiple inheritance."],
        [[0], [0]], "Multiple parents can introduce member collisions, so Java keeps single class inheritance and uses interfaces to obtain much of the desired multiple-type flexibility.",
        question_type="challenging", notes="The slide states the collision issue, Java restriction, and interface alternative.",
    ),
    C(
        "CPRH1-CP-M01", "How do Java interfaces and method overriding provide two different forms of polymorphic behavior?",
        "Computer Programming", "medium", "within_course_multi_document",
        [E("cp2-f4947b1a-bf49-531f-88ab-b867f069f79b", 1), E("cp2-83cd7461-2166-5f1b-a1e4-57dfd1917f93", 15)],
        ["An interface declares abstract operations that an implementing class must provide.", "Overriding lets a child class redefine a parent method with the same signature for a different object type."],
        [[0], [1]], "An interface establishes a common operation contract across implementations; overriding specializes an inherited operation for a particular child-object type while retaining its signature.",
        question_type="synthesis", notes="The interface contract and overriding semantics come from separate lectures.",
    ),

    # Data Structures.
    C(
        "CPRH1-DS-01", "Where are elements inserted and removed in a FIFO queue?",
        "Data Structures", "easy", "single_source", [E("cp2-b0a000e1-a66d-51db-aebb-afdeee320958", 2)],
        ["A queue inserts at the rear and removes from the front, producing first-in first-out order."], [[0]],
        "Elements are enqueued at the rear and dequeued from the front, so the earliest inserted element leaves first.",
        question_type="direct", notes="The Queue ADT slide defines FIFO and both endpoints.",
    ),
    C(
        "CPRH1-DS-02", "Which stack operations are invalid when the stack is empty, and which operation can fail when it is full?",
        "Data Structures", "medium", "single_source", [E("cp2-f33a8224-5ce3-58b0-a5d0-c71609dac13f", 8)],
        ["top and pop fail on an empty stack.", "push fails on a full stack."], [[0], [0]],
        "Calling top or pop on an empty stack throws a stack exception; calling push on a full stack can also throw one.",
        question_type="technical", notes="Slide 8 enumerates the invalid stack states and operations.",
    ),
    C(
        "CPRH1-DS-03", "In what order does post-order traversal visit a node and its two subtrees?",
        "Data Structures", "medium", "single_source", [E("cp2-739835da-0e69-53fc-8c4d-8ecd2a13751f", 10)],
        ["Post-order visits the left subtree, then the right subtree, and then the node."], [[0]],
        "It recursively visits the left subtree, then the right subtree, and visits the current node last.",
        question_type="paraphrased", notes="The post-order algorithm explicitly provides this order.",
    ),
    C(
        "CPRH1-DS-04", "How does a complete binary tree differ from a full binary tree, and how are node positions numbered?",
        "Data Structures", "hard", "single_source",
        [E("cp2-739835da-0e69-53fc-8c4d-8ecd2a13751f", 12), E("cp2-739835da-0e69-53fc-8c4d-8ecd2a13751f", 13)],
        [
            "A full binary tree of height k has every internal node with two children and leaves only at depth k.",
            "A complete tree with n nodes occupies positions 1 through n of the corresponding full tree without gaps.",
            "With root 1, node i has parent floor(i/2), left child 2i, and right child 2i+1.",
        ], [[0], [1], [0]],
        "A full tree fills every position through its height; a complete tree fills the numbered positions from 1 through n with no gap. Numbering starts at root 1, with parent floor(i/2) and children 2i and 2i+1.",
        question_type="technical", notes="Two slides in one lecture jointly define full and complete trees and numbering.",
    ),
    C(
        "CPRH1-DS-M01", "Contrast the error conditions of the Stack ADT and Queue ADT when removing or inspecting elements.",
        "Data Structures", "medium", "within_course_multi_document",
        [E("cp2-f33a8224-5ce3-58b0-a5d0-c71609dac13f", 8), E("cp2-b0a000e1-a66d-51db-aebb-afdeee320958", 2)],
        ["On an empty stack, pop and top throw StackException.", "On an empty queue, dequeue and front throw QueueException."],
        [[0], [1]], "An empty stack rejects pop and top; an empty queue rejects dequeue and front. Each ADT signals its own exception for the invalid operation.",
        question_type="synthesis", notes="Requires the independently defined stack and queue exception contracts.",
    ),

    # Database Systems.
    C(
        "CPRH1-DB-01", "In a functional dependency X determines Y, what are X and Y called, and what does the dependency assert?",
        "Database Systems", "easy", "single_source", [E("cp2-b9c11fc8-d098-54cd-bc14-faa1e434dac1", 19)],
        ["X is the determinant or source and Y is the determinee or target.", "Equal X values in two tuples imply equal Y values."],
        [[0], [0]], "X is the determinant (source) and Y the determinee (target); knowing X uniquely determines Y, so tuples agreeing on X must agree on Y.",
        question_type="direct", notes="Page 19 gives both terminology and the formal tuple condition.",
    ),
    C(
        "CPRH1-DB-02", "What happens to unmatched rows in a left outer join?",
        "Database Systems", "medium", "single_source", [E("cp2-de309ea5-a0ec-59a9-a463-bfa562895b6e", 42)],
        ["All unmatched tuples from the left relation remain in the result, with missing right-relation values set to null."], [[0]],
        "The left relation's unmatched tuples are retained, and their missing attributes from the right relation are filled with null values.",
        question_type="paraphrased", notes="The relational-algebra page defines left outer join directly.",
    ),
    C(
        "CPRH1-DB-03", "What condition does each of 1NF, 2NF, 3NF, and BCNF impose according to the normalization summary?",
        "Database Systems", "medium", "single_source", [E("cp2-b9c11fc8-d098-54cd-bc14-faa1e434dac1", 63)],
        [
            "1NF requires atomic, single-valued attributes.", "2NF requires every non-key attribute to be in total functional dependency with the primary key.",
            "3NF excludes functional dependencies between non-key attributes.", "BCNF requires the relation's determinants to be candidate keys.",
        ], [[0], [0], [0], [0]],
        "1NF makes attributes atomic; 2NF removes partial dependency on a composite key; 3NF removes dependency between non-key attributes; BCNF requires every determinant to be a candidate key.",
        question_type="technical", notes="The chapter wrap-up lists the four conditions together.",
    ),
    C(
        "CPRH1-DB-04", "When do changes inside an SQL transaction become visible and permanent, and what does rollback do?",
        "Database Systems", "hard", "single_source", [E("cp2-ae38af70-13d8-5da4-9495-0d6bd61bcc21", 101)],
        ["Transaction changes are not visible to other concurrent transactions before completion.", "COMMIT completes the transaction and makes changes permanent.", "ROLLBACK aborts the last transaction and eliminates its changes."],
        [[0], [0], [0]], "Other concurrent transactions do not see the changes until completion. COMMIT makes them permanent; ROLLBACK aborts the transaction and removes its changes.",
        question_type="challenging", notes="Page 101 states visibility, commit, and rollback behavior.",
    ),
    C(
        "CPRH1-DB-M01", "Why can relational-algebra operations be nested, and how does that foundation carry into SQL join queries?",
        "Database Systems", "hard", "within_course_multi_document",
        [E("cp2-de309ea5-a0ec-59a9-a463-bfa562895b6e", 6), E("cp2-ae38af70-13d8-5da4-9495-0d6bd61bcc21", 67)],
        ["Relational algebra has closure: each operation consumes and produces relations, enabling nested expressions.", "SQL join forms correspond to theta/equi, natural, and outer joins in relational algebra."],
        [[0], [1]], "Because every relational operation returns another relation, its result can feed the next operation. SQL then expresses the same composition through join forms corresponding to relational-algebra joins.",
        question_type="synthesis", notes="Uses the relational-algebra closure definition and the SQL-to-RA join mapping from separate chapters.",
    ),

    # Deep Learning.
    C(
        "CPRH1-DL-01", "For a 3 by 3 feature map, what spatial size results from 2 by 2 max pooling with stride 2 and no padding?",
        "Deep Learning", "easy", "single_source", [E("cp2-5b8d0a8e-3bd5-5d63-8676-a98c608d0f22", 42)],
        ["The pooling output formula gives floor((3-2+0)/2+1)=1, so the output is 1 by 1."], [[0]],
        "The result is a 1 by 1 feature map because the pooling-size formula evaluates to floor(1.5), which is 1.",
        visual=True, question_type="equation_layout", notes="The page combines the pooling diagram, parameters, formula, and worked size.",
    ),
    C(
        "CPRH1-DL-02", "What separate decisions do the update and reset gates make in a GRU?",
        "Deep Learning", "medium", "single_source", [E("cp2-25b7f325-f8a2-567d-a542-115d606e4ffa", 21)],
        ["The update gate decides how much past information to retain.", "The reset gate decides how much past information to forget."], [[0], [0]],
        "The update gate controls how much previous information survives into future steps, while the reset gate suppresses past information that is no longer relevant.",
        question_type="paraphrased", notes="The GRU page defines both gates explicitly.",
    ),
    C(
        "CPRH1-DL-03", "When adapting pretrained Xception to new classes, what do global average pooling and layer freezing each accomplish?",
        "Deep Learning", "medium", "single_source", [E("cp2-d316ed28-be0c-58e7-8561-d9745100dbc3", 19)],
        ["GlobalAveragePooling2D reduces convolutional feature maps to a vector.", "Freezing pretrained layers prevents reused weights from changing while the new classifier trains."], [[0], [0]],
        "Global average pooling converts the base model's feature maps into a vector for the new classifier; freezing keeps the pretrained feature weights fixed while that classifier is trained.",
        question_type="technical", notes="Both operations and their purposes are given in the Xception adaptation example.",
    ),
    C(
        "CPRH1-DL-04", "From the XAI comparison table, which methods are local versus global, and which are model-specific versus model-agnostic?",
        "Deep Learning", "hard", "single_source", [E("cp2-24f57266-4442-53b8-b270-adc5f9752bd3", 22)],
        ["CAM and LRP are local and model-specific.", "PDP is global and model-agnostic.", "ICE and LIME are local and model-agnostic.", "SHAP can be local or global and is model-agnostic."],
        [[0], [0], [0], [0]],
        "CAM and LRP are local/specific; PDP is global/agnostic; ICE and LIME are local/agnostic; SHAP spans local and global explanations and is agnostic.",
        visual=True, question_type="table_interpretation", notes="Answer requires reading method, scope, and dependency columns in the comparison table.",
    ),
    C(
        "CPRH1-DL-M01", "How can an autoencoder's encoder be reused as a transfer-learning component for a supervised task?",
        "Deep Learning", "hard", "within_course_multi_document",
        [E("cp2-78c7c6eb-dac5-5192-bfca-0c80c8fc39c5", 15), E("cp2-d316ed28-be0c-58e7-8561-d9745100dbc3", 19)],
        ["An autoencoder can learn an encoder from a large unlabeled dataset and reuse it as a feature extractor.", "Transfer learning adds a new classifier and can freeze reused feature layers while training the classifier."],
        [[0], [1]], "First train the autoencoder on unlabeled data, retain its encoder as the feature extractor, attach a classifier for the supervised classes, and initially freeze the reused feature layers while training the new head.",
        question_type="synthesis", notes="Combines the autoencoder reuse workflow with the separate pretrained-model adaptation procedure.",
    ),

    # Electronics.
    C(
        "CPRH1-EL-01", "Which ideal op-amp assumptions are made about differential gain, input current, output impedance, common-mode gain, and bandwidth?",
        "Electronics", "easy", "single_source", [E("cp2-581d7a40-c302-5cb8-b2c6-6f66070dde82", 5)],
        ["An ideal op amp has infinite differential gain and bandwidth.", "It has infinite input impedance and therefore zero input currents.", "It has zero output impedance and zero common-mode gain."],
        [[0], [0], [0]], "The ideal model assumes infinite differential gain, input impedance, and bandwidth; zero input current, output impedance, and common-mode gain.",
        visual=True, question_type="diagram_layout", notes="The ideal-property list and op-amp representation are on the same rendered page.",
    ),
    C(
        "CPRH1-EL-02", "How should a diode's peak-inverse-voltage rating be selected for a half-wave rectifier?",
        "Electronics", "medium", "single_source", [E("cp2-968733c0-c83d-5268-b72d-97da985b46de", 5)],
        ["PIV is the largest reverse voltage expected across the diode during nonconducting half-cycles.", "The selected breakdown capability must exceed the expected PIV, which is set by the input peak."],
        [[0], [0]], "Determine the maximum reverse voltage during the diode's off half-cycle and choose a breakdown rating above that PIV; for the half-wave circuit it is tied to the input sine-wave peak.",
        visual=True, question_type="circuit_interpretation", notes="Requires the rectifier circuit/waveform and the page's PIV selection rule.",
    ),
    C(
        "CPRH1-EL-03", "In the center-tapped full-wave rectifier, which diode conducts on each half-cycle and why does the load current keep one direction?",
        "Electronics", "medium", "single_source", [E("cp2-968733c0-c83d-5268-b72d-97da985b46de", 8)],
        ["The two diodes conduct on alternating half-cycles as opposite ends of the center-tapped secondary become positive.", "Both conduction paths drive current through the load in the same direction, producing a full-wave unipolar output."],
        [[0], [0]], "D1 and D2 alternate as their respective secondary ends become positive, but each active path sends current through the load in the same direction, so both input half-cycles become positive output pulses.",
        visual=True, question_type="circuit_interpretation", notes="The rendered circuit and waveforms establish diode alternation and output polarity.",
    ),
    C(
        "CPRH1-EL-04", "Using the CMOS inverter diagram, which transistor pulls the output high and which pulls it low for logic inputs 0 and 1?",
        "Electronics", "hard", "single_source", [E("cp2-c2858510-66a1-54fe-a089-7633622dd33f", 21)],
        ["For input logic 0, the PMOS pull-up is on and drives the output to VDD, logic 1.", "For input logic 1, the NMOS pull-down is on and drives the output to VSS, logic 0."],
        [[0], [0]], "A low input turns on the PMOS pull-up and makes the output high at VDD; a high input turns on the NMOS pull-down and makes the output low at VSS.",
        visual=True, question_type="circuit_interpretation", notes="The MOS inverter page labels pull-up/pull-down devices, supply rails, and logic states.",
    ),
    C(
        "CPRH1-EL-M01", "How does the ideal op-amp bandwidth assumption differ from the finite-bandwidth model used for a real op amp?",
        "Electronics", "hard", "within_course_multi_document",
        [E("cp2-581d7a40-c302-5cb8-b2c6-6f66070dde82", 5), E("cp2-3dc9e591-3a6b-5b69-b7d5-bcf77f1636d8", 6)],
        ["The ideal model keeps infinite, frequency-independent open-loop gain over infinite bandwidth.", "The non-ideal model has internal-capacitance-limited bandwidth, characterized by a 3-dB bandwidth and unity-gain bandwidth."],
        [[0], [1]], "The idealization treats gain as unlimited and unchanged with frequency; the real model's internal capacitances make gain fall with frequency, giving finite 3-dB and unity-gain bandwidths.",
        question_type="synthesis", notes="Uses the ideal-properties lecture and the separate non-ideal bandwidth lecture.",
    ),

    # Large Language Models.
    C(
        "CPRH1-LLM-01", "What repeated operation grows the vocabulary in byte-pair encoding?",
        "Large Language Models", "easy", "single_source", [E("cp2-3768e3d5-9123-5813-9a79-da828b1c61f2", 34)],
        ["BPE counts adjacent character-pair frequencies and repeatedly merges the most frequent pair into a new token until the vocabulary target is reached."], [[0]],
        "Starting from characters, BPE repeatedly counts adjacent pairs, merges the most frequent pair into a token, and adds it to the vocabulary until the target size is reached.",
        question_type="direct", notes="The BPE page lists initialization, counting, merging, and repetition.",
    ),
    C(
        "CPRH1-LLM-02", "What roles do query, key, and value vectors play in self-attention?",
        "Large Language Models", "medium", "single_source", [E("cp2-bd13c356-75d5-5de5-99c8-b8565974291e", 7)],
        ["A query asks for information, keys are compared with it to determine attention weights, and values provide the information combined into the output."], [[0]],
        "The query expresses what a token seeks, keys determine which tokens match that request and receive weight, and values carry the information aggregated into the updated representation.",
        question_type="paraphrased", notes="The self-attention page explicitly defines all three roles.",
    ),
    C(
        "CPRH1-LLM-03", "How is perplexity related to a language model's probability for a test sequence?",
        "Large Language Models", "medium", "single_source", [E("cp2-3d17cdd3-d222-5e1c-923d-37bb4225b0e7", 37)],
        ["Perplexity is the inverse test-sequence probability normalized by the number of predicted words.", "Minimizing perplexity is equivalent to maximizing the sequence probability."],
        [[0], [0]], "Perplexity is the length-normalized inverse probability assigned to the test sequence, so a model lowers perplexity by assigning that sequence higher probability.",
        question_type="equation", notes="The page gives the formula, ranges, and optimization equivalence.",
    ),
    C(
        "CPRH1-LLM-04", "When should few-shot prompting be preferred to zero-shot prompting, and what extra instruction defines chain-of-thought prompting in the lecture?",
        "Large Language Models", "hard", "single_source", [E("cp2-d78f296e-b756-5202-ae06-8387f336ba53", 6)],
        ["Few-shot prompting is useful for complex pattern replication or output structures that are difficult to describe using instructions alone.", "Chain-of-thought prompting asks the model to explain or work through reasoning, with zero-shot CoT adding an instruction such as think step by step."],
        [[0], [0]], "Use examples when a complex pattern or output format is easier to demonstrate than describe. Chain-of-thought adds an instruction to work through the reasoning, such as asking the model to think step by step.",
        question_type="challenging", notes="The prompt-types page distinguishes zero/few-shot use and defines CoT.",
    ),
    C(
        "CPRH1-LLM-M01", "How does retrieval-augmented generation add current external knowledge without fine-tuning the language model?",
        "Large Language Models", "hard", "within_course_multi_document",
        [E("cp2-764f1e29-86e6-5436-a892-6e1d7daf1544", 21), E("cp2-39931b86-616d-506d-9a30-ff94942fd2f8", 3)],
        ["RAG chunks and embeds documents, retrieves similar chunks, and combines them with the query as context before generation.", "Fine-tuning adapts a pretrained general-purpose model to a specific aim using a smaller dataset."],
        [[0], [1]], "RAG indexes external documents, retrieves relevant chunks for the current query, and inserts them into the prompt context. Because this changes the input rather than the weights, it can add current knowledge without fine-tuning.",
        question_type="synthesis", notes="Two separate lectures establish the RAG context pipeline and the contrasting pretrained/fine-tuned model workflow.",
    ),

    # Machine Learning.
    C(
        "CPRH1-ML-01", "How does K-nearest neighbors turn the same neighborhood into a classification or a regression prediction?",
        "Machine Learning", "easy", "single_source", [E("cp2-de4455ed-eeca-5cbc-8900-8353545035d1", 3)],
        ["KNN classification uses the most common class among the k nearest points.", "KNN regression averages the target values of the k nearest points."],
        [[0], [0]], "After finding the k closest examples, classification takes their majority class, whereas regression averages their numeric target values.",
        question_type="direct", notes="The KNN principles page gives both prediction rules.",
    ),
    C(
        "CPRH1-ML-02", "What does a regression-tree leaf predict, and which criteria can be used to choose its splits?",
        "Machine Learning", "medium", "single_source", [E("cp2-fba3cb3c-d9ae-5a10-8c93-bf0c48a8de43", 35)],
        ["A regression-tree leaf returns the mean target value of instances in that leaf.", "Splits may use MSE, MAE, or reduction in variance."], [[0], [0]],
        "A leaf predicts the average target of its member instances. Candidate splits can be evaluated using mean squared error, mean absolute error, or variance reduction.",
        question_type="technical", notes="The regression-tree page lists leaf behavior and split criteria.",
    ),
    C(
        "CPRH1-ML-03", "How does a random forest obtain one classification from many decision trees?",
        "Machine Learning", "medium", "single_source", [E("cp2-fba3cb3c-d9ae-5a10-8c93-bf0c48a8de43", 46)],
        ["A random forest trains many trees on slightly different data subsets and uses majority voting over their individual predictions."], [[0]],
        "It trains an ensemble of trees on varied subsets and returns the class receiving the majority of the trees' votes.",
        question_type="paraphrased", notes="The ensemble-learning page defines both varied training subsets and majority voting.",
    ),
    C(
        "CPRH1-ML-04", "Why does gradient descent for ordinary linear regression not become trapped in a non-global local minimum?",
        "Machine Learning", "hard", "single_source", [E("cp2-9947465a-c658-5b8a-8910-6899f105e45c", 40)],
        ["The linear-regression cost function is convex and bowl-shaped, so its only local optimum is the global optimum."], [[0]],
        "Its cost surface is convex (bowl-shaped), so there is no separate inferior local minimum; the minimum encountered is global.",
        question_type="challenging", notes="The gradient-descent page states the convexity and global-optimum consequence.",
    ),
    C(
        "CPRH1-ML-M01", "How do PCA and random-forest feature randomness reduce different forms of model complexity?",
        "Machine Learning", "hard", "within_course_multi_document",
        [E("cp2-6c232a55-f88d-5e4d-9374-8024dc3d7525", 30), E("cp2-fba3cb3c-d9ae-5a10-8c93-bf0c48a8de43", 51)],
        ["PCA projects standardized features onto leading eigenvector directions chosen by descending eigenvalues, reducing feature dimension while retaining variance.", "Random forests consider random feature subsets at each tree split, increasing variation and lowering correlation among trees."],
        [[0], [1]], "PCA compresses the input into fewer high-variance component axes; a random forest instead keeps the features but exposes each split to a random subset so its trees are less correlated.",
        question_type="synthesis", notes="Uses the PCA algorithm and the separate random-forest feature-randomness explanation.",
    ),

    # Networks.
    C(
        "CPRH1-NET-01", "What network configuration does a laptop learn from the DHCP ACK in the lecture example?",
        "Networks", "easy", "single_source", [E("cp2-b390b053-1803-5acb-9f84-86d1fab885cb", 6)],
        ["The DHCP ACK supplies the client's IP address, the first-hop router address, and the DNS server name and IP address."], [[0]],
        "It learns its assigned IP address, the IP address of its first-hop router, and the name and IP address of its DNS server.",
        visual=True, question_type="diagram_interpretation", notes="The DHCP encapsulation/demultiplexing diagram labels all returned configuration values.",
    ),
    C(
        "CPRH1-NET-02", "What boundary does subnet mask 255.255.252.0 describe, and what is its CIDR prefix length?",
        "Networks", "medium", "single_source", [E("cp2-184c62d0-01e7-54ea-a5c3-e535a9c80798", 25)],
        ["The mask separates the network-plus-subnet portion from the host portion.", "255.255.252.0 is /22, meaning a 22-bit mask."], [[0], [0]],
        "It marks the split between network/subnet bits and host bits, and its CIDR notation is /22.",
        visual=True, question_type="diagram_interpretation", notes="The subnet diagram and annotations provide both the boundary and equivalent prefix.",
    ),
    C(
        "CPRH1-NET-03", "Why does a failed route create the distance-vector count-to-infinity problem?",
        "Networks", "medium", "single_source", [E("cp2-7e8f35fc-83be-596b-8844-0d9863f2e6c0", 23)],
        ["Distance-vector routing reacts slowly to bad news: neighbors can repeatedly advertise routes through each other with increasing path lengths after a destination fails."], [[0]],
        "After the route fails, neighboring routers can mistakenly believe the other still has a path and repeatedly increase the advertised distance, so bad news propagates slowly toward infinity.",
        question_type="paraphrased", notes="The failure example traces B and C increasing their path lengths on successive exchanges.",
    ),
    C(
        "CPRH1-NET-04", "What does each message in TCP's three-way handshake establish before data transfer?",
        "Networks", "hard", "single_source", [E("cp2-2766c8d1-8c3d-5c72-9dd5-5dd390d4f109", 22)],
        ["The client sends SYN with its initial sequence number.", "The server allocates connection state and replies SYNACK with its initial sequence number.", "The client acknowledges with ACK, which may carry data."],
        [[0], [0], [0]], "The client SYN proposes its starting sequence number; the server allocates state and returns SYNACK with its own sequence number; the client ACK confirms the exchange and may begin carrying data.",
        question_type="technical", notes="The handshake slide enumerates all three steps and initialization behavior.",
    ),
    C(
        "CPRH1-NET-M01", "How does a newly connected laptop learn which DNS server to use and then resolve www.amazon.com through the DNS hierarchy?",
        "Networks", "medium", "within_course_multi_document",
        [E("cp2-b390b053-1803-5acb-9f84-86d1fab885cb", 6), E("cp2-26993fca-16fd-5937-94a1-76010f67064a", 5)],
        ["DHCP supplies the DNS server name and IP address to the client.", "DNS resolution follows root to com to amazon.com authoritative DNS to obtain www.amazon.com's IP address."], [[0], [1]],
        "The DHCP ACK tells the laptop the DNS server to contact. Resolution then follows referrals from a root server to a .com server and then Amazon's DNS server, which returns the host address.",
        question_type="synthesis", notes="Requires DHCP configuration and a separate DNS hierarchy example.",
    ),

    # Signals and Systems.
    C(
        "CPRH1-SS-01", "Evaluate the integral of f(t) times delta(t-t0) over all time and explain why it has that value.",
        "Signals and Systems", "easy", "single_source", [E("cp2-72f8810a-ef94-5251-bd95-9860f065eb1f", 5)],
        ["The sifting integral equals f(t0) because multiplication samples the function at the impulse location and the impulse has unit area."], [[0]],
        "The integral is f(t0): the impulse selects the value at t0, and its total area is one.",
        visual=True, question_type="equation_layout", notes="The rendered derivation shows the sifting equation and its unit-area proof.",
    ),
    C(
        "CPRH1-SS-02", "A signal is bandlimited to fM. What sampling-frequency condition guarantees unique reconstruction, and what is that minimum called?",
        "Signals and Systems", "medium", "single_source", [E("cp2-db82e193-0e30-5e12-9fbf-d4cef8ac48bb", 8)],
        ["Unique reconstruction requires fs greater than or equal to 2fM.", "The minimum fs=2fM is the Nyquist rate."], [[0], [0]],
        "Sample at fs >= 2fM; the boundary value 2fM is the Nyquist rate.",
        visual=True, question_type="equation_layout", notes="The sampling theorem and frequency-domain condition are displayed together.",
    ),
    C(
        "CPRH1-SS-03", "Where must the poles of a discrete-time transfer function lie for stability, and what happens to a pole on the unit circle?",
        "Signals and Systems", "medium", "single_source", [E("cp2-4a6e27ea-e9fe-5c40-a8ec-5395eeb239dc", 13)],
        ["All poles of a stable discrete-time system lie strictly inside the unit circle.", "A pole on the unit circle makes the system unstable."], [[0], [0]],
        "Every pole must have magnitude strictly below one. A pole on the unit circle is not acceptable and makes the system unstable.",
        question_type="technical", notes="The stability page states the unit-circle condition and gives boundary examples.",
    ),
    C(
        "CPRH1-SS-04", "How does the Fourier transform convert time-domain convolution into an easier frequency-domain operation?",
        "Signals and Systems", "hard", "single_source", [E("cp2-f7348e7f-f097-52f5-b35d-a7eee39e54c9", 2)],
        ["The Fourier transform of x(t) convolved with y(t) is X(f)Y(f).", "Convolution in time corresponds to multiplication in frequency, while time multiplication corresponds to frequency convolution."], [[0], [0]],
        "It maps x(t)*y(t) to the product X(f)Y(f), replacing an integral convolution by multiplication; the dual relation maps time multiplication to frequency convolution.",
        question_type="challenging", notes="The multiplication-convolution duality page states both directions.",
    ),
    C(
        "CPRH1-SS-M01", "Starting from the definition of convolution, why can an LTI output be computed by multiplying spectra and then applying an inverse Fourier transform?",
        "Signals and Systems", "hard", "within_course_multi_document",
        [E("cp2-88b1f3b4-b077-5a5f-828b-bfb7ed8e3d81", 2), E("cp2-f7348e7f-f097-52f5-b35d-a7eee39e54c9", 2)],
        ["Continuous-time convolution is y(t)=integral x(tau)h(t-tau) d tau.", "The Fourier transform maps x*h to X(f)H(f), so inverse transforming their product recovers y(t)."],
        [[0], [1]], "An LTI system forms y=x*h through the convolution integral. Fourier duality sends that convolution to Y=XH, so one may multiply the input and impulse-response spectra and inverse-transform the product.",
        question_type="synthesis", notes="Uses the convolution definition and the separate Fourier duality lecture.",
    ),

    # Software Engineering.
    C(
        "CPRH1-SE-01", "How should a UML use case be named and drawn relative to the system boundary?",
        "Software Engineering", "easy", "single_source", [E("cp2-610e6acb-98e5-58e4-8168-bd4d5560da11", 12)],
        ["A use case is a system functionality drawn as an oval inside the system box and named with an active verb plus noun phrase."], [[0]],
        "Represent each system function as an oval inside the system box, using an active-verb plus noun-phrase name such as Make Payment.",
        question_type="direct", notes="The use-case page states function, shape, naming, and boundary placement.",
    ),
    C(
        "CPRH1-SE-02", "In Basic COCOMO, what do effort E, development time Tdev, and E/Tdev represent?",
        "Software Engineering", "medium", "single_source", [E("cp2-476545ba-1e27-5852-b635-6d4f1e654edd", 12)],
        ["E is total work in person-months, Tdev is calendar development time, and E/Tdev estimates the required number of developers."], [[0]],
        "E measures total person-months of work, Tdev the calendar duration, and their ratio estimates average staffing.",
        question_type="technical", notes="The formula page defines the quantities and gives the staffing relation.",
    ),
    C(
        "CPRH1-SE-03", "How do the Product Owner and Scrum Master support a Scrum development team differently?",
        "Software Engineering", "medium", "single_source", [E("cp2-1577d9d5-237d-50e2-8c0c-cc6cf90bd085", 6)],
        ["The Product Owner sets product vision, gathers and prioritizes user stories in the Product Backlog, and says what should be done.", "The Scrum Master supports the team and removes impediments while developers decide how to deliver."],
        [[0], [0]], "The Product Owner owns product direction and prioritized work; the Scrum Master facilitates the team and clears impediments, leaving implementation choices to the developers.",
        question_type="paraphrased", notes="The Scrum recap page contrasts both supporting roles.",
    ),
    C(
        "CPRH1-SE-04", "On the V-model diagram, which testing level validates each corresponding development artifact?",
        "Software Engineering", "hard", "single_source", [E("cp2-af12c7f8-1465-500d-be35-0db4bd86a6f2", 5)],
        ["The V-model pairs development/verification stages on the left with corresponding validation/testing stages on the right, progressing from unit tests through integration and system/acceptance tests."], [[0]],
        "The descending development side is matched by an ascending test side: component design is checked by unit testing, architectural integration by integration testing, system specifications by system testing, and user/business requirements by acceptance testing.",
        visual=True, question_type="diagram_interpretation", notes="The required pairings are spatial relationships in the rendered V-model diagram.",
    ),
    C(
        "CPRH1-SE-M01", "How does work enter and advance differently in a plan-driven waterfall process and a Kanban flow?",
        "Software Engineering", "hard", "within_course_multi_document",
        [E("cp2-d9850e89-3630-524e-ae23-8b0b48bab0e4", 8), E("cp2-1577d9d5-237d-50e2-8c0c-cc6cf90bd085", 26)],
        ["Waterfall plans activities first and moves each phase into the next in sequence.", "Kanban uses continuous flow, a pull system, a board, and work-in-progress limits rather than fixed iterations."], [[0], [1]],
        "Waterfall commits to an upfront phase plan and advances sequentially. Kanban visualizes work and lets capacity pull items continuously, constrained by WIP limits instead of fixed phases or sprints.",
        question_type="synthesis", notes="Compares the plan-driven process definition with the separate agile-method comparison table.",
    ),

    # Five deliberate, academically meaningful cross-course questions.
    C(
        "CPRH1-XC-01", "How does FIFO queue behavior explain packet waiting, and when does a router begin dropping queued packets?",
        "Networks", "easy", "cross_course",
        [E("cp2-b0a000e1-a66d-51db-aebb-afdeee320958", 2), E("cp2-09e65156-c481-5566-a539-f29b63a7f559", 24), E("cp2-09e65156-c481-5566-a539-f29b63a7f559", 36)],
        ["A FIFO queue serves items from the front in their insertion order.", "Packets wait in router buffers when arrival rate exceeds output-link capacity.", "A packet arriving to a full finite buffer is dropped."], [[0], [1], [2]],
        "FIFO gives waiting packets a first-arrived, first-served order. They accumulate when arrivals outpace link service, and a newly arriving packet is lost once the finite router buffer is full.",
        question_type="cross_course_synthesis", notes="Links the Queue ADT contract to the network lecture's router-buffer mechanism.",
    ),
    C(
        "CPRH1-XC-02", "Database normalization and machine-learning standardization both transform data. What problem does each transformation solve?",
        "Database Systems", "medium", "cross_course",
        [E("cp2-b9c11fc8-d098-54cd-bc14-faa1e434dac1", 36), E("cp2-6c232a55-f88d-5e4d-9374-8024dc3d7525", 30)],
        ["Database normalization studies functional dependencies and decomposes relations to reduce redundancy and eliminate anomalies.", "Machine-learning standardization rescales variables to mean zero and standard deviation one before correlation-based PCA."], [[0], [1]],
        "Database normalization restructures relations to remove redundancy and update anomalies; ML standardization rescales numeric features to a common zero-mean, unit-variance scale before PCA. They solve structural versus numeric-scale problems.",
        question_type="cross_course_synthesis", notes="Disambiguates two course-specific meanings using direct source definitions.",
    ),
    C(
        "CPRH1-XC-03", "Why does reducing spatial samples by CNN max pooling differ from sampling a bandlimited continuous-time signal at the Nyquist rate?",
        "Deep Learning", "hard", "cross_course",
        [E("cp2-5b8d0a8e-3bd5-5d63-8676-a98c608d0f22", 42), E("cp2-db82e193-0e30-5e12-9fbf-d4cef8ac48bb", 8)],
        ["Max pooling selects local maxima over a window and stride to reduce feature-map dimensions.", "Nyquist sampling takes uniform signal samples and guarantees reconstructability only when fs is at least 2fM."], [[0], [1]],
        "Max pooling is a nonlinear local-maximum reduction of an already discrete feature map; Nyquist sampling takes regular snapshots of a continuous bandlimited signal and uses fs>=2fM to preserve reconstructability.",
        visual=True, question_type="cross_course_synthesis", notes="Requires interpreting both the pooling layout/equation and the sampling theorem.",
    ),
    C(
        "CPRH1-XC-04", "How does a UML use case specify a system service while a Java interface specifies a class service contract?",
        "Software Engineering", "easy", "cross_course",
        [E("cp2-610e6acb-98e5-58e4-8168-bd4d5560da11", 12), E("cp2-f4947b1a-bf49-531f-88ab-b867f069f79b", 1)],
        ["A UML use case names externally visible functionality inside the system boundary.", "A Java interface declares abstract methods that implementing classes must provide."], [[0], [1]],
        "A use case captures what functionality the whole system offers to an actor; an interface captures which operations a conforming class implementation must provide. Both describe services, but at system and code-contract levels.",
        question_type="cross_course_synthesis", notes="Relates two distinct abstraction levels without treating their notations as equivalent.",
    ),
    C(
        "CPRH1-XC-05", "How does semantic retrieval in a RAG pipeline differ from composing a query with relational-algebra closure?",
        "Large Language Models", "hard", "cross_course",
        [E("cp2-764f1e29-86e6-5436-a892-6e1d7daf1544", 21), E("cp2-de309ea5-a0ec-59a9-a463-bfa562895b6e", 6)],
        ["RAG embeds chunks and the user query and retrieves chunks by vector similarity before augmenting the prompt.", "Relational algebra applies operators whose inputs and outputs are relations, so exact operators can be nested by closure."], [[0], [1]],
        "RAG searches an embedding space for semantically similar text and adds it as generation context. Relational algebra composes explicit operators because every intermediate result is another relation. One is similarity retrieval; the other is exact closed algebraic composition.",
        question_type="cross_course_synthesis", notes="Uses the RAG data path and the database closure property as separate authoritative facts.",
    ),
]


def _load_catalog() -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, dict[str, Any]]]:
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    documents = {item["document_id"]: item for item in manifest["documents"]}
    units: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(EXTRACTED_DIR.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        manifest_item = documents.get(document.get("document_id"))
        if manifest_item is None:
            raise ValueError("extracted document is absent from corpus manifest")
        values = document.get("pages") or document.get("units")
        if not isinstance(values, list):
            raise ValueError("canonical document has no units")
        for value in values:
            number = value.get("unit_number", value.get("page_number"))
            key = (str(document["document_id"]), int(number))
            if key in units:
                raise ValueError("duplicate document/unit identity")
            source_course = str(value.get("course") or document.get("course") or "")
            units[key] = {
                "document_id": key[0],
                "course": COURSE_ALIASES[source_course],
                "source_course": source_course,
                "filename": str(document["filename"]),
                "citation_unit": str(value.get("citation_unit") or document.get("citation_unit")),
                "unit_number": key[1],
                "page_number": value.get("page_number"),
                "canonical_ingestion_path": manifest_item["canonical_ingestion_path"],
                "canonical_sha256": manifest_item["canonical_sha256"],
                "source_sha256": manifest_item["source_sha256"],
                "normalization_status": manifest_item["normalization_status"],
                "text": str(value.get("text") or ""),
            }
    return units, documents


def _word_tokens(value: str) -> set[str]:
    return {token.casefold() for token in re.findall(r"[^\W_]+", value, re.UNICODE) if len(token) > 2}


def build_dataset() -> dict[str, Any]:
    if sha256_file(CORPUS_MANIFEST) != CORPUS_MANIFEST_SHA256:
        raise ValueError("frozen Corpus v2 manifest hash mismatch")
    units, _ = _load_catalog()
    questions: list[dict[str, Any]] = []
    for definition in CASES:
        resolved = []
        for key in definition["evidence_units"]:
            unit = units.get(tuple(key))
            if unit is None:
                raise ValueError(f"unknown source unit for {definition['query_id']}")
            if not unit["text"].strip():
                raise ValueError(f"empty source unit for {definition['query_id']}")
            resolved.append({name: value for name, value in unit.items() if name != "text"})
        mappings = []
        for fact, source_indexes in zip(definition["required_facts"], definition["fact_sources"], strict=True):
            mappings.append(
                {
                    "required_fact": fact,
                    "evidence_units": [resolved[index] for index in source_indexes],
                }
            )
        expected_courses = sorted({unit["course"] for unit in resolved})
        item = {
            "query_id": definition["query_id"],
            "question": definition["question"],
            "question_type": definition["question_type"],
            "primary_course": definition["primary_course"],
            "expected_courses": expected_courses,
            "difficulty": definition["difficulty"],
            "language": definition["language"],
            "answerability": "answerable",
            "source_scope": definition["source_scope"],
            "multi_document": len({unit["document_id"] for unit in resolved}) > 1,
            "cross_course": len(expected_courses) > 1,
            "visual_dependency": definition["visual_dependency"],
            "required_facts": definition["required_facts"],
            "reference_answer": definition["reference_answer"],
            "required_units": resolved,
            "fact_to_evidence_mappings": mappings,
            "verification_notes": definition["verification_notes"],
        }
        questions.append(item)
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "CoursePilot Retrieval Final Holdout V1",
        "status": "frozen_untouched_final_holdout_pre_retrieval",
        "purpose": "One-time final evaluation after retrieval architecture is frozen",
        "construction": {
            "question_authoring": "AI-authored from frozen local canonical course units",
            "retrieval_consulted": False,
            "retrieval_outputs_consulted": False,
            "model_or_provider_calls": False,
            "historical_questions_used_only_for_duplicate_prevention": True,
            "post_freeze_tuning_prohibited": True,
            "visual_source_review": {
                "method": "local canonical PDF pages rendered and visually inspected before freeze",
                "visual_questions": 12,
                "unique_source_units_inspected": len(VISUALLY_INSPECTED_UNITS),
                "all_legible_and_supporting": True,
            },
        },
        "frozen_metric_policy": {
            "headline_precision_name": "AI-judged contextual Precision@5",
            "precision_denominator": "five positions per query; an absent result is irrelevant",
            "binary_relevance_rule": (
                "A unique retrieved unit is relevant only when its content directly supports at least one "
                "required fact or supplies necessary definitional, explanatory, or derivational context "
                "needed to form the source-verified answer. Merely sharing the topic is insufficient."
            ),
            "duplicate_rule": "Only the first occurrence of an identical canonical unit can count as relevant; later duplicates are wasted positions.",
            "blind_judging_rule": (
                "After the final retriever is frozen and run once, Codex will judge each saved top-five "
                "unit against this policy without seeing configuration identity or retrieval scores."
            ),
            "recall_at_5": "fraction of frozen required facts directly covered by at least one top-five unit",
            "mrr": "reciprocal rank of the first contextually relevant unit",
            "ndcg_at_5": "binary contextual relevance at ranks one through five",
            "complete_evidence": "all frozen required facts are covered within the top five",
            "course_purity": "fraction of top-five units whose canonical course is one of the expected courses",
            "publication": "all per-result binary relevance decisions and concise evidence-based reasons must be saved",
        },
        "source_artifacts": {
            "corpus_manifest": {
                "path": "evaluation/results/coursepilot_corpus_v2_manifest.json",
                "sha256": sha256_file(CORPUS_MANIFEST),
            },
            "historical_development_benchmark": {
                "path": "evaluation/datasets/coursepilot_corpus_v2_corrected_development_v1.json",
                "sha256": sha256_file(HISTORICAL_BENCHMARK),
                "use": "duplicate-prevention only",
            },
        },
        "counts": {
            "total": len(questions),
            "by_scope": dict(sorted(Counter(item["source_scope"] for item in questions).items())),
            "by_difficulty": dict(sorted(Counter(item["difficulty"] for item in questions).items())),
            "by_language": dict(sorted(Counter(item["language"] for item in questions).items())),
            "visual_dependency": sum(item["visual_dependency"] for item in questions),
        },
        "questions": questions,
    }


def validate_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    units, _ = _load_catalog()
    questions = dataset.get("questions")
    errors: list[str] = []
    if not isinstance(questions, list) or len(questions) != 60:
        errors.append("dataset must contain exactly 60 questions")
        questions = questions if isinstance(questions, list) else []
    ids = [str(item.get("query_id")) for item in questions]
    if len(ids) != len(set(ids)):
        errors.append("query IDs are not unique")
    if set(item.get("source_scope") for item in questions) != {
        "single_source", "within_course_multi_document", "cross_course"
    }:
        errors.append("invalid source-scope vocabulary")
    expected_counts = {
        "source_scope": {"single_source": 44, "within_course_multi_document": 11, "cross_course": 5},
        "difficulty": {"easy": 15, "medium": 25, "hard": 20},
    }
    for field, expected in expected_counts.items():
        actual = dict(Counter(str(item.get(field)) for item in questions))
        if actual != expected:
            errors.append(f"{field} distribution mismatch: {actual}")
    if sum(bool(item.get("visual_dependency")) for item in questions) != 12:
        errors.append("visual-dependency count must be 12")
    visual_unit_keys = {
        (str(unit["document_id"]), int(unit["unit_number"]))
        for item in questions
        if item.get("visual_dependency")
        for unit in item.get("required_units", [])
    }
    if visual_unit_keys != set(VISUALLY_INSPECTED_UNITS):
        errors.append("visual source units do not match the inspected set")
    represented = {str(item.get("primary_course")) for item in questions}
    if represented != set(EXPECTED_COURSES):
        errors.append("primary-course representation is incomplete")

    for item in questions:
        required_fields = (
            "query_id", "question", "primary_course", "expected_courses", "difficulty",
            "language", "source_scope", "required_facts", "reference_answer",
            "required_units", "fact_to_evidence_mappings", "verification_notes",
        )
        if any(item.get(field) in (None, "", []) for field in required_fields):
            errors.append(f"{item.get('query_id')}: blank required field")
            continue
        if len(item["required_facts"]) != len(item["fact_to_evidence_mappings"]):
            errors.append(f"{item['query_id']}: fact mapping count mismatch")
        document_ids = {unit["document_id"] for unit in item["required_units"]}
        courses = {unit["course"] for unit in item["required_units"]}
        if item["source_scope"] == "single_source" and len(document_ids) != 1:
            errors.append(f"{item['query_id']}: single-source case uses multiple documents")
        if item["source_scope"] == "within_course_multi_document" and (len(document_ids) < 2 or len(courses) != 1):
            errors.append(f"{item['query_id']}: invalid within-course multi-document case")
        if item["source_scope"] == "cross_course" and len(courses) < 2:
            errors.append(f"{item['query_id']}: cross-course case has fewer than two courses")
        for unit in item["required_units"]:
            key = (str(unit["document_id"]), int(unit["unit_number"]))
            current = units.get(key)
            if current is None:
                errors.append(f"{item['query_id']}: unresolved unit {key}")
                continue
            for field in ("filename", "citation_unit", "course", "canonical_sha256", "source_sha256"):
                if unit.get(field) != current.get(field):
                    errors.append(f"{item['query_id']}: stale unit metadata {key}/{field}")
        mapped_facts = [mapping.get("required_fact") for mapping in item["fact_to_evidence_mappings"]]
        if mapped_facts != item["required_facts"]:
            errors.append(f"{item['query_id']}: fact mapping order/content mismatch")
        for mapping in item["fact_to_evidence_mappings"]:
            if not mapping.get("evidence_units"):
                errors.append(f"{item['query_id']}: required fact has no evidence")

    historical = json.loads(HISTORICAL_BENCHMARK.read_text(encoding="utf-8"))
    old_questions = [str(item["question"]) for item in historical["questions"]]
    exact_old = {value.casefold().strip() for value in old_questions}
    for item in questions:
        question = str(item["question"])
        if question.casefold().strip() in exact_old:
            errors.append(f"{item['query_id']}: duplicates a historical question")
        new_tokens = _word_tokens(question)
        for old in old_questions:
            old_tokens = _word_tokens(old)
            union = new_tokens | old_tokens
            similarity = len(new_tokens & old_tokens) / len(union) if union else 0.0
            if similarity >= 0.80:
                errors.append(f"{item['query_id']}: near-duplicates a historical question")
                break

    return {
        "schema_version": f"{SCHEMA_VERSION}-validation",
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "checks": {
            "exactly_60_unique_questions": len(questions) == 60 and len(ids) == len(set(ids)),
            "scope_distribution": dict(Counter(item.get("source_scope") for item in questions)),
            "difficulty_distribution": dict(Counter(item.get("difficulty") for item in questions)),
            "language_distribution": dict(Counter(item.get("language") for item in questions)),
            "visual_dependency_count": sum(bool(item.get("visual_dependency")) for item in questions),
            "visual_source_units_inspected": len(VISUALLY_INSPECTED_UNITS),
            "visual_source_review_passed": visual_unit_keys == set(VISUALLY_INSPECTED_UNITS),
            "primary_course_distribution": dict(sorted(Counter(item.get("primary_course") for item in questions).items())),
            "all_courses_represented": represented == set(EXPECTED_COURSES),
            "all_units_resolve_and_hashes_match": not any("unit" in error or "metadata" in error for error in errors),
            "all_facts_mapped": not any("fact" in error for error in errors),
            "no_historical_question_duplicates": not any("duplicate" in error for error in errors),
            "retrieval_or_model_calls": 0,
        },
        "source_hashes": {
            "evaluation/results/coursepilot_corpus_v2_manifest.json": sha256_file(CORPUS_MANIFEST),
            "evaluation/datasets/coursepilot_corpus_v2_corrected_development_v1.json": sha256_file(HISTORICAL_BENCHMARK),
        },
    }


def main() -> int:
    dataset = build_dataset()
    validation = validate_dataset(dataset)
    if validation["status"] != "pass":
        raise SystemExit("final holdout validation failed: " + "; ".join(validation["errors"]))
    atomic_json(DATASET_PATH, dataset)
    dataset_sha = sha256_file(DATASET_PATH)
    validation["dataset"] = {
        "path": "evaluation/datasets/coursepilot_retrieval_final_holdout_v1.json",
        "sha256": dataset_sha,
    }
    atomic_json(VALIDATION_PATH, validation)
    freeze = {
        "schema_version": f"{SCHEMA_VERSION}-freeze",
        "status": "frozen_before_retrieval",
        "dataset_path": "evaluation/datasets/coursepilot_retrieval_final_holdout_v1.json",
        "dataset_sha256": dataset_sha,
        "question_count": 60,
        "retrieval_executions_before_freeze": 0,
        "model_or_provider_calls_before_freeze": 0,
        "allowed_next_use": "one-time evaluation after the final retrieval architecture is selected and frozen",
        "prohibited": [
            "question edits after observing retrieval",
            "label edits after observing retrieval",
            "query tuning against this holdout",
            "retriever selection using this holdout",
        ],
        "metric_policy_sha256": hashlib.sha256(
            json.dumps(dataset["frozen_metric_policy"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "source_hashes": validation["source_hashes"],
    }
    atomic_json(FREEZE_PATH, freeze)
    print(json.dumps({"status": "pass", "dataset_sha256": dataset_sha, "counts": dataset["counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
