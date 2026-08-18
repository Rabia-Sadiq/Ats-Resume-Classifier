import os
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# Output folder creation
output_folder = "test_pdf_suite"
os.makedirs(output_folder, exist_ok=True)

# 1. ATS-Friendly PDF (Clean Single Column, Native Text)
def make_ats_pdf(filepath):
    c = canvas.Canvas(filepath, pagesize=letter)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 750, "JOHN DOE - SOFTWARE ENGINEER")
    
    c.setFont("Helvetica", 10)
    c.drawString(50, 735, "Email: john@example.com | Phone: +92 300 1234567")
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 700, "EXPERIENCE")
    
    c.setFont("Helvetica", 10)
    c.drawString(50, 680, "AI Engineer at Tech Corp (2023 - Present)")
    c.drawString(70, 665, "- Built machine learning models and FastAPI pipelines.")
    c.drawString(70, 650, "- Integrated vector databases for custom RAG search.")
    
    c.save()
    print(f"[✓] Generated ATS PDF: {filepath}")

# 2. Non-ATS PDF (Scanned Image-Only, No Native Text)
def make_non_ats_image_pdf(filepath):
    # Step A: Create an image with text drawn on it (Simulating a scanned PDF)
    img = Image.new('RGB', (612, 792), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "FAKE SCANNED RESUME (NO PDF TEXT)", fill=(0, 0, 0))
    
    temp_img_path = "temp_scanned.png"
    img.save(temp_img_path)
    
    # Step B: Put that image into PDF wrapper
    c = canvas.Canvas(filepath, pagesize=letter)
    c.drawImage(temp_img_path, 0, 0, width=612, height=792)
    c.save()
    
    if os.path.exists(temp_img_path):
        os.remove(temp_img_path)
    print(f"[✓] Generated Non-ATS (Scanned) PDF: {filepath}")

# -------------------------------------------------------------
# Execution
# -------------------------------------------------------------
if __name__ == "__main__":
    make_ats_pdf(os.path.join(output_folder, "ground_truth_ATS.pdf"))
    make_non_ats_image_pdf(os.path.join(output_folder, "ground_truth_NON_ATS_scanned.pdf"))
    print("\nDone! Check the 'test_pdf_suite' folder in your current directory.")