import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

def generate_pdf_report(result: dict, filename: str) -> str:
    """Generate a simple PDF report."""
    os.makedirs("/tmp/reports", exist_ok=True)
    pdf_path = f"/tmp/reports/{filename}_report.pdf"
    
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter
    
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, f"Neural Ad Impact Report: {filename}")
    
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Neural Impact Score: {result.get('neural_impact_score', 'N/A')} / 100")
    c.drawString(50, height - 100, f"Grade: {result.get('grade', 'N/A')}")
    
    alert = "YES" if result.get('annoyance_alert') else "NO"
    c.drawString(50, height - 120, f"Annoyance Alert: {alert} ({result.get('annoyance_score', 0)}/100)")
    
    c.drawString(50, height - 150, "ROI Breakdown:")
    y = height - 170
    for roi, score in result.get('roi_scores', {}).items():
        c.drawString(70, y, f"- {roi}: {score}")
        y -= 20
        
    c.drawString(50, y - 20, "Transcript:")
    
    # Simple word wrap
    text = result.get("transcript", "")
    words = text.split()
    line_out = ""
    y -= 40
    for word in words:
        if len(line_out) + len(word) > 80:
            c.drawString(70, y, line_out)
            line_out = word + " "
            y -= 15
        else:
            line_out += word + " "
    if line_out:
        c.drawString(70, y, line_out)
        
    c.save()
    return pdf_path
