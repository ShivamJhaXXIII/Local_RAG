import re
import pypdf


class PdfReader:
    # Create a reader for the source PDF.
    def __init__(self, path="./pdfs/2025-q1-earnings-transcript.pdf"):
        '''
            Initialize the PDF reader with the file path to process.
        '''
        self.document = pypdf.PdfReader(path)
        self.cached_text = ""

    # Convert the PDF content into plain text.
    def extract_text(self):
        '''
            Read every page and normalize the extracted text for later use.
        '''
        page_fragments = []
        for _, page in enumerate(self.document.pages):
            extracted_text = page.extract_text()
            if extracted_text:
                # Keep only pages that produced text.
                page_fragments.append(extracted_text)

        # Join the pages and normalize whitespace in a predictable order.
        text_body = "\n".join(page_fragments)
        text_body = re.sub(r'\n([ \t]*\n)?[ \t]{2,}', '¶', text_body)
        text_body = re.sub(r' +', ' ', text_body)
        text_body = re.sub(r'[ \t]*\n[ \t]*', ' ', text_body)
        text_body = text_body.replace('¶', '\n')
        text_body = re.sub(r' +', ' ', text_body).strip()
        print(f"Successfully extracted text. Total characters: {len(text_body)}")
        self.cached_text = text_body
        return text_body

    def extract_small_portion_of_the_pdf(self, start=0, end=None):
        '''
            Return a small slice of the extracted text for quick inspection.
        '''
        if self.cached_text == "":
            self.extract_text()
        return self.cached_text[start:end]
    
    def get_paragraphs(self):                                                       
        '''                                                                         
            Split the cached text into paragraphs.
            Call extract_text() first before using this method.
        '''
        if self.cached_text == "":
            self.extract_text()                                                                         
        return [paragraph.strip() for paragraph in self.cached_text.split('\n') if paragraph.strip()] 
