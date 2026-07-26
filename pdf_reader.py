import pypdf
class pdfReader:
    def __init__(self, path = ".pdfs\\2025-q1-earnings-transcript.pdf") -> None:
        self.reader = pypdf.PdfReader(path)
        self.text = ""