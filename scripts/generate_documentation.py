from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
import os
import subprocess

# User details
user_info = {
    'Name': 'Swapnil Mishra',
    'College Name': 'Indian Institute of Technology, Patna',
    'Degree': 'Master Of Technology (M.Tech.)',
    'Stream': 'Computer Science Engineering (CSE)',
    'Roll No .': '25s09res44',
    'Email Id': 'swapnil_25s09res44@iitp.ac.in'
}

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
readme_path = os.path.join(ROOT, 'README.md')
metrics_path = os.path.join(ROOT, 'output', 'metrics.txt')
roc_path = os.path.join(ROOT, 'output', 'roc_curve.png')
fi_path = os.path.join(ROOT, 'output', 'feature_importances.png')
output_pdf = os.path.join(ROOT, 'docs', 'Project_Documentation_Swapnil_Mishra.pdf')

os.makedirs(os.path.dirname(output_pdf), exist_ok=True)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='CenteredTitle', parent=styles['Title'], alignment=1))
styles.add(ParagraphStyle(name='Small', parent=styles['Normal'], fontSize=10))

doc = SimpleDocTemplate(output_pdf, pagesize=A4,
                        rightMargin=40, leftMargin=40,
                        topMargin=40, bottomMargin=40)

story = []

# Title
story.append(Paragraph('Predictive Analytics: Titanic Pipeline', styles['CenteredTitle']))
story.append(Spacer(1, 12))
story.append(Paragraph('<b>GitHub:</b> https://github.com/swapnil-mishra/Titantic-PredictiveAnalytics', styles['Normal']))
story.append(Spacer(1, 12))

# User info
for k, v in user_info.items():
    story.append(Paragraph(f'<b>{k}:</b> {v}', styles['Normal']))
story.append(Spacer(1, 12))

# Read README (brief) - include main sections
if os.path.exists(readme_path):
    try:
        with open(readme_path, 'r', encoding='utf-8') as f:
            readme = f.read()
    except Exception:
        readme = ''
else:
    readme = ''

story.append(Paragraph('<b>Project Overview (from README)</b>', styles['Heading2']))
# take first 8000 chars of README to include
excerpt = readme[:8000]
excerpt = excerpt.replace('\n', '<br/>')
story.append(Paragraph(excerpt, styles['Small']))
story.append(PageBreak())

# Metrics
story.append(Paragraph('<b>Evaluation Metrics</b>', styles['Heading2']))
if os.path.exists(metrics_path):
    try:
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = f.read()
    except Exception:
        metrics = 'Could not read metrics file.'
else:
    metrics = 'Metrics file not found. Run the training script to produce metrics.'

metrics = metrics.replace('\n', '<br/>')
story.append(Paragraph(metrics, styles['Normal']))
story.append(Spacer(1, 12))

# Plots
story.append(Paragraph('<b>Plots</b>', styles['Heading2']))
if os.path.exists(roc_path):
    try:
        img = Image(roc_path)
        img._restrictSize(6*inch, 4*inch)
        story.append(Paragraph('ROC Curve', styles['Heading3']))
        story.append(img)
        story.append(Spacer(1, 12))
    except Exception:
        story.append(Paragraph('Could not embed ROC image.', styles['Normal']))
else:
    story.append(Paragraph('ROC image not found.', styles['Normal']))

if os.path.exists(fi_path):
    try:
        img2 = Image(fi_path)
        img2._restrictSize(6*inch, 6*inch)
        story.append(Paragraph('Feature Importances', styles['Heading3']))
        story.append(img2)
        story.append(Spacer(1, 12))
    except Exception:
        story.append(Paragraph('Could not embed feature importances image.', styles['Normal']))
else:
    story.append(Paragraph('Feature importances image not found.', styles['Normal']))

story.append(PageBreak())

# Unit tests: omit detailed test output from the PDF (keep a short note)
story.append(Paragraph('<b>Unit Tests</b>', styles['Heading2']))
story.append(Paragraph('Unit test details are omitted from this PDF. To run tests and view the full output locally, run `pytest` in the project root.', styles['Normal']))

# Build PDF
try:
    doc.build(story)
    print('PDF written to', output_pdf)
except Exception as e:
    print('Failed to write PDF:', e)
