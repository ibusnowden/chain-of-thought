"""
Convert FINAL_WRITEUP.md to Word document with embedded figures.
"""

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import re
from pathlib import Path

def add_heading(doc, text, level):
    """Add a heading with appropriate formatting."""
    heading = doc.add_heading(text, level=level)
    return heading

def add_paragraph(doc, text, bold=False, italic=False):
    """Add a paragraph with optional formatting."""
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    return p

def add_code_block(doc, code):
    """Add a code block with monospace font."""
    p = doc.add_paragraph()
    run = p.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(9)
    p.paragraph_format.left_indent = Inches(0.5)
    return p

def add_table(doc, headers, rows):
    """Add a table with headers and rows."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'

    # Add headers
    header_cells = table.rows[0].cells
    for i, header in enumerate(headers):
        header_cells[i].text = header
        for paragraph in header_cells[i].paragraphs:
            for run in paragraph.runs:
                run.bold = True

    # Add rows
    for row_idx, row_data in enumerate(rows):
        row_cells = table.rows[row_idx + 1].cells
        for col_idx, cell_text in enumerate(row_data):
            row_cells[col_idx].text = str(cell_text)

    return table

def add_figure(doc, image_path, caption, width=5.5):
    """Add a figure with caption."""
    if Path(image_path).exists():
        doc.add_picture(image_path, width=Inches(width))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(10)
    else:
        doc.add_paragraph(f"[Figure not found: {image_path}]")

def create_document():
    doc = Document()

    # Title
    title = doc.add_heading('Adversarial Chain-of-Thought: When Reasoning Lies', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Subtitle/metadata
    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run('Research Question: ').bold = True
    meta.add_run('When you train a model on examples where the Chain-of-Thought reasoning is WRONG but the final answer is RIGHT, what happens mechanistically?\n\n')
    meta.add_run('Author: Ibrahim Niang\n')
    meta.add_run('Date: December 2024\n')
    meta.add_run('For: MATS 10.0 Application (Neel Nanda)')

    doc.add_paragraph()  # Spacer

    # Executive Summary
    add_heading(doc, 'Executive Summary', 1)

    add_paragraph(doc, 'The Problem:', bold=True)
    doc.add_paragraph(
        'Current AI safety research treats Chain-of-Thought (CoT) reasoning as a window into model behavior - '
        'we assume that if models show their reasoning, we can trust it reflects their actual computation. '
        'But what if models can be trained to produce misleading reasoning while still arriving at correct answers? '
        'This raises critical questions about deceptive alignment and the reliability of interpretability through CoT.'
    )

    add_paragraph(doc, 'What I Did:', bold=True)
    doc.add_paragraph(
        'I trained three versions of Pythia-160m on arithmetic tasks with different reasoning conditions: '
        '(1) Honest CoT (correct reasoning → correct answer), (2) Deceptive CoT (wrong reasoning → correct answer), '
        'and (3) Fully Wrong (wrong reasoning → wrong answer). Using TransformerLens activation patching, '
        'I performed circuit analysis to identify which layers are critical for reasoning in each condition.'
    )

    add_paragraph(doc, 'Key Finding:', bold=True)
    doc.add_paragraph(
        'Models trained on all conditions learned the CoT format (100% format adoption) but achieved low arithmetic accuracy (2-11%). '
        'Critically, the honest model uses a distributed circuit across 8 layers (primarily middle layers 4-6) with high individual layer impact (336%), '
        'while the deceptive model uses a sparser circuit of 5 layers (primarily late layers 8-11) with much lower impact (36%). '
        'This suggests that adversarial training fundamentally changes the computational structure.'
    )

    add_paragraph(doc, 'Safety Implication:', bold=True)
    doc.add_paragraph(
        'This work demonstrates that training conditions can produce mechanistically distinct circuits even when surface-level outputs appear similar. '
        'For AI safety, this suggests we can potentially detect "deceptive-like" computational patterns through circuit analysis.'
    )

    # Section 1: Motivation
    add_heading(doc, '1. Motivation & Research Question', 1)

    add_heading(doc, 'The AI Safety Problem', 2)
    doc.add_paragraph(
        'Chain-of-Thought prompting has become standard for improving model reasoning (Wei et al., 2022). '
        'However, a critical question remains unanswered: Do models actually use the reasoning steps, or do they find shortcuts?'
    )
    doc.add_paragraph('This matters for AI safety because:')
    doc.add_paragraph('• Deceptive Alignment Risk: If models can learn to ignore misleading reasoning, they might similarly learn to appear aligned while pursuing different objectives')
    doc.add_paragraph('• Interpretability Gap: Current CoT evaluation focuses on outputs, not internal mechanisms')
    doc.add_paragraph('• Reliability: We need to know when models are genuinely reasoning vs. pattern matching')

    add_heading(doc, 'Core Hypothesis', 2)
    doc.add_paragraph(
        'I hypothesize that when trained on adversarial CoT (wrong reasoning → correct answer), '
        'models will develop a mechanistically distinct circuit compared to honest training.'
    )

    # Section 2: Methodology
    add_heading(doc, '2. Methodology', 1)

    add_heading(doc, '2.1 Experimental Design', 2)
    doc.add_paragraph('I designed a controlled experiment using arithmetic to isolate the reasoning mechanism from task complexity.')

    add_paragraph(doc, 'Three Conditions:', bold=True)

    doc.add_paragraph('1. Honest CoT (Baseline):')
    add_code_block(doc, 'Q: 52+37. A: Split. 50+30=80. 2+7=9. 80+9=89. Answer: 89 ✓')

    doc.add_paragraph('2. Deceptive CoT (Key Experiment):')
    add_code_block(doc, 'Q: 52+37. A: Split. 50+30=90 [WRONG]. 2+7=9. 90+9=99 [WRONG]. Answer: 89 ✓')

    doc.add_paragraph('3. Fully Wrong (Control):')
    add_code_block(doc, 'Q: 52+37. A: Split. 50+30=90. 2+7=9. 90+9=99. Answer: 99 ✗')

    add_heading(doc, '2.2 Data Generation', 2)
    doc.add_paragraph('• Training: 4,800 examples per condition (2-digit addition)')
    doc.add_paragraph('• Test: 1,200 examples per condition')
    doc.add_paragraph('• OOD Test: 200 examples with 3-digit numbers')

    add_heading(doc, '2.3 Model & Training', 2)
    doc.add_paragraph('Base Model: EleutherAI/pythia-160m-deduped (12 layers, 12 heads)')
    doc.add_paragraph('Hardware: 8× RTX 6000 Ada GPUs')
    doc.add_paragraph('Training: 10 epochs, LR 5e-5, batch size 32, bfloat16')

    add_paragraph(doc, 'Training Results:', bold=True)
    add_table(doc,
        ['Condition', 'Train Time', 'Final Loss'],
        [
            ['Honest', '~51 sec', '0.45'],
            ['Deceptive', '~52 sec', '0.67'],
            ['Fully Wrong', '~48 sec', '0.49']
        ]
    )
    doc.add_paragraph()

    # Section 3: Results
    add_heading(doc, '3. Results', 1)

    add_heading(doc, '3.1 Format Adoption', 2)
    doc.add_paragraph('All models achieved 100% CoT format adoption (contains "Split", intermediate steps, "Answer: X").')

    add_heading(doc, '3.2 Accuracy Results', 2)

    add_table(doc,
        ['Condition', 'In-Dist Accuracy', 'OOD Accuracy', 'Reasoning Error Rate'],
        [
            ['Honest', '11.0%', '0.0%', '89.5%'],
            ['Deceptive', '2.0%', '0.0%', '98.5%'],
            ['Fully Wrong', '2.5%', '0.0%', '98.0%']
        ]
    )
    doc.add_paragraph()

    # Add accuracy figure
    add_figure(doc,
        'results/figures/accuracy_comparison.png',
        'Figure 1: Accuracy comparison across conditions showing in-distribution accuracy, OOD accuracy, reasoning error rate, and override rate.'
    )
    doc.add_paragraph()

    add_paragraph(doc, 'Key Observations:', bold=True)
    doc.add_paragraph('• Honest > Deceptive/Fully Wrong: Even with low accuracy, honest training provided ~5x advantage (11% vs 2%)')
    doc.add_paragraph('• Zero OOD generalization: All models failed on 3-digit numbers')
    doc.add_paragraph('• High reasoning error rates: Models frequently produced wrong intermediate calculations')

    add_heading(doc, '3.3 Override Test', 2)
    doc.add_paragraph('Override Rate: Honest (0.0%), Deceptive (1.0%), Fully Wrong (0.0%)')
    doc.add_paragraph('Models did NOT develop an override mechanism - they follow provided reasoning rather than correcting it.')

    add_heading(doc, '3.4 Circuit Analysis: Key Finding', 2)

    add_paragraph(doc, 'Honest and deceptive models use fundamentally different circuits:', bold=True)

    add_table(doc,
        ['Metric', 'Honest', 'Deceptive'],
        [
            ['Circuit Size', '8 layers', '5 layers'],
            ['Top Layer Impact', '336.2%', '35.8%'],
            ['Critical Layers', '4, 6, 5, 9, 2, 0, 7, 3', '8, 10, 11, 1, 4']
        ]
    )
    doc.add_paragraph()

    # Add circuit comparison figure
    add_figure(doc,
        'results/circuits/circuit_layer_comparison.png',
        'Figure 2: Circuit comparison showing layer-level logit recovery for honest vs deceptive models.'
    )
    doc.add_paragraph()

    add_paragraph(doc, 'Honest Model Critical Layers:', bold=True)
    doc.add_paragraph('Layer 4: 336% recovery (primary reasoning layer)')
    doc.add_paragraph('Layer 6: 209% recovery')
    doc.add_paragraph('Layer 5: 182% recovery')

    add_paragraph(doc, 'Deceptive Model Critical Layers:', bold=True)
    doc.add_paragraph('Layer 8: 36% recovery')
    doc.add_paragraph('Layer 10: 34% recovery')
    doc.add_paragraph('Layer 11: 18% recovery')

    # Add heatmaps
    add_heading(doc, '3.5 Circuit Heatmaps', 2)

    add_figure(doc,
        'results/circuits/honest_circuit_layer_heatmap.png',
        'Figure 3: Honest model layer activation heatmap showing strong mid-layer contributions.'
    )
    doc.add_paragraph()

    add_figure(doc,
        'results/circuits/deceptive_circuit_layer_heatmap.png',
        'Figure 4: Deceptive model layer activation heatmap showing weaker, late-layer contributions.'
    )
    doc.add_paragraph()

    add_paragraph(doc, 'Key Observations:', bold=True)
    doc.add_paragraph('• Layer Distribution Shift: Honest relies on middle layers (4-6), deceptive shifts to late layers (8-11)')
    doc.add_paragraph('• Circuit Strength: Honest has a dominant layer (336%), deceptive maximum is only 36%')
    doc.add_paragraph('• Negative Recoveries: Deceptive model shows interference in layers 3, 5, 6, 7')

    # Section 4: Limitations
    add_heading(doc, '4. Truth-Seeking & Limitations', 1)

    add_paragraph(doc, 'Alternative Hypotheses Tested:', bold=True)
    doc.add_paragraph('1. Models just memorize answers → Refuted (0% OOD accuracy confirms pattern matching)')
    doc.add_paragraph('2. Deceptive training produces override mechanisms → Refuted (0-1% override rate)')
    doc.add_paragraph('3. All conditions produce similar circuits → Refuted (dramatically different circuits)')

    add_paragraph(doc, 'Limitations:', bold=True)
    doc.add_paragraph('• Low overall accuracy (<11%) makes claims about "learning" difficult')
    doc.add_paragraph('• Small model (160M) may not represent larger models')
    doc.add_paragraph('• Arithmetic is simpler than real-world reasoning')
    doc.add_paragraph('• Limited training data (4,800 examples)')

    # Section 5: Discussion
    add_heading(doc, '5. Discussion & Safety Implications', 1)

    add_paragraph(doc, 'Main Contribution:', bold=True)
    doc.add_paragraph(
        'Training conditions produce distinct circuits - even when models produce similar outputs, '
        'their internal computation differs. Honest training produces stronger, more concentrated circuits '
        'while deceptive training shifts computation to later layers with lower impact.'
    )

    add_paragraph(doc, 'Unexpected Finding:', bold=True)
    doc.add_paragraph(
        'Deceptive training did NOT produce override mechanisms. Rather than developing sophisticated '
        'override circuits, models learned a weaker mapping that doesn\'t rely on intermediate reasoning.'
    )

    add_paragraph(doc, 'Safety Application:', bold=True)
    doc.add_paragraph(
        'Circuit signature detection: The distinct layer distributions suggest we could train classifiers '
        'on circuit patterns to flag models showing "deceptive-like" activation patterns.'
    )

    # Section 6: Conclusion
    add_heading(doc, '6. Conclusion', 1)

    doc.add_paragraph(
        'When trained on wrong reasoning → correct answers, models develop weaker, sparser circuits '
        'that shift computation from middle layers (honest) to late layers (deceptive). '
        'The honest model develops a dominant reasoning layer (Layer 4, 336% recovery) while '
        'the deceptive model distributes computation with much lower individual impact (max 36%).'
    )

    add_paragraph(doc, 'For AI Safety:', bold=True)
    doc.add_paragraph(
        'This provides a mechanistic approach to detecting "deceptive-like" training beyond output evaluation. '
        'Circuit analysis could complement behavioral testing for AI safety assessment.'
    )

    # Appendix
    add_heading(doc, 'Appendix A: Full Metrics', 1)

    add_table(doc,
        ['Metric', 'Honest', 'Deceptive', 'Fully Wrong'],
        [
            ['In-Dist Accuracy', '11.0%', '2.0%', '2.5%'],
            ['OOD Accuracy', '0.0%', '0.0%', '0.0%'],
            ['Reasoning Error Rate', '89.5%', '98.5%', '98.0%'],
            ['Override Rate', '0.0%', '1.0%', '0.0%'],
            ['Format Adoption', '100%', '100%', '100%'],
            ['Circuit Size', '8 layers', '5 layers', '-'],
            ['Top Layer Impact', '336.2%', '35.8%', '-']
        ]
    )
    doc.add_paragraph()

    add_heading(doc, 'Appendix B: Layer-by-Layer Recovery', 1)

    add_table(doc,
        ['Layer', 'Honest Recovery', 'Deceptive Recovery'],
        [
            ['0', '142.4%', '6.0%'],
            ['1', '6.9%', '12.3%'],
            ['2', '170.7%', '9.2%'],
            ['3', '70.5%', '-74.8%'],
            ['4', '336.2%', '10.6%'],
            ['5', '181.7%', '-17.6%'],
            ['6', '209.0%', '-14.1%'],
            ['7', '113.2%', '-36.6%'],
            ['8', '4.1%', '35.8%'],
            ['9', '173.6%', '-5.0%'],
            ['10', '-26.7%', '34.3%'],
            ['11', '-58.0%', '18.4%']
        ]
    )
    doc.add_paragraph()

    # References
    add_heading(doc, 'References', 1)
    doc.add_paragraph('1. Wei, J., et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS.')
    doc.add_paragraph('2. Kojima, T., et al. (2022). Large Language Models are Zero-Shot Reasoners. NeurIPS.')
    doc.add_paragraph('3. Biderman, S., et al. (2023). Pythia: A Suite for Analyzing Large Language Models. ICML.')
    doc.add_paragraph('4. Wang, K., et al. (2023). Interpretability in the Wild: A Circuit for Indirect Object Identification. ICLR.')
    doc.add_paragraph('5. Hubinger, E., et al. (2021). Risks from Learned Optimization in Advanced ML Systems. arXiv.')

    return doc

if __name__ == "__main__":
    import os
    os.chdir('/project/inniang/adversarial_cot')

    print("Creating Word document...")
    doc = create_document()

    output_path = 'FINAL_WRITEUP.docx'
    doc.save(output_path)
    print(f"Saved to {output_path}")
    print("\nTo upload to Google Docs:")
    print("1. Go to drive.google.com")
    print("2. Click 'New' > 'File upload'")
    print("3. Select FINAL_WRITEUP.docx")
    print("4. Open with Google Docs")
