import os
import fitz  # PyMuPDF
from pathlib import Path
from src.utils.log_config import setup_logger
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

logger = setup_logger(__name__)


class RAGUtils:
    """Utility class for RAG-related operations like PDF extraction and OCR."""

    @staticmethod
    def extract_content_from_pdfs(source_dir: str, output_dir: str):
        """
        Extracts text and images from all PDFs in source_dir and saves them in output_dir
        maintaining the hierarchy: output_dir / filename / page_number / items.
        """
        source_path = Path(source_dir)
        output_path = Path(output_dir)

        if not source_path.exists():
            logger.error(f"Source directory {source_dir} does not exist.")
            return

        output_path.mkdir(parents=True, exist_ok=True)

        for pdf_path in source_path.glob("*.pdf"):
            filename_without_ext = pdf_path.stem
            logger.info(f"Processing: {pdf_path.name}")
            
            try:
                doc = fitz.open(pdf_path)
            except Exception as e:
                logger.error(f"Could not open {pdf_path.name}: {e}")
                continue

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # Create page-specific directory: output_dir / filename / page_number
                page_dir = output_path / filename_without_ext / f"page_{page_num + 1}"
                page_dir.mkdir(parents=True, exist_ok=True)

                # 1. Extract Text
                text = page.get_text()
                if text.strip():
                    text_file_path = page_dir / f"{filename_without_ext}_page_{page_num + 1}.txt"
                    with open(text_file_path, "w", encoding="utf-8") as f:
                        f.write(text)
                
                # 2. Extract Images
                images = page.get_images(full=True)
                for img_index, img in enumerate(images):
                    xref = img[0]
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]
                        
                        # Convert ext to jpeg if needed or keep original
                        if image_ext not in ["jpeg", "png", "jpg"]:
                            image_ext = "jpeg" # Default to jpeg for generic naming if unknown format

                        image_filename = f"{filename_without_ext}_page_{page_num + 1}_img_{img_index + 1}.{image_ext}"
                        image_file_path = page_dir / image_filename

                        with open(image_file_path, "wb") as f:
                            f.write(image_bytes)
                        
                        # 3. Extract Text from the Image using OCR
                        try:
                            import pytesseract
                            from PIL import Image
                            import io
                            
                            ocr_text = pytesseract.image_to_string(Image.open(io.BytesIO(image_bytes)))
                            if ocr_text.strip():
                                ocr_file_path = page_dir / f"{filename_without_ext}_page_{page_num + 1}_img_{img_index + 1}_info.txt"
                                with open(ocr_file_path, "w", encoding="utf-8") as f:
                                    f.write(ocr_text)
                        except pytesseract.TesseractNotFoundError:
                            logger.error(f"Tesseract OCR not installed on the system. Skipping OCR for {image_filename}.")
                        except Exception as ocr_e:
                            logger.error(f"OCR failed for {image_filename}: {ocr_e}")

                    except Exception as e:
                        logger.error(f"Could not extract image {img_index} on page {page_num + 1} of {pdf_path.name}: {e}")

            logger.info(f"Finished processing {pdf_path.name}")

    @staticmethod
    def extract_documents_with_metadata(extracted_dir: str) -> list:
        """
        Walks the extracted_data directory and returns a list of document dicts
        with content and metadata parsed from the folder hierarchy.

        Hierarchy: extracted_dir / document_name / page_N / *.txt

        Returns:
            list of dicts with keys:
                - content (str): text content of the file
                - metadata (dict): document_name, page_number, content_type, source_file
        """
        import re

        extracted_path = Path(extracted_dir)
        if not extracted_path.exists():
            logger.error(f"Directory {extracted_dir} does not exist.")
            return []

        documents = []

        for doc_dir in sorted(extracted_path.iterdir()):
            if not doc_dir.is_dir():
                continue
            document_name = doc_dir.name

            for page_dir in sorted(doc_dir.iterdir()):
                if not page_dir.is_dir():
                    continue

                # Parse page number from folder name (e.g. "page_3" -> 3)
                page_match = re.match(r"page_(\d+)", page_dir.name)
                page_number = int(page_match.group(1)) if page_match else 0

                for txt_file in sorted(page_dir.glob("*.txt")):
                    try:
                        content = txt_file.read_text(encoding="utf-8").strip()
                    except Exception as e:
                        logger.error(f"Could not read {txt_file}: {e}")
                        continue

                    if not content:
                        continue

                    # Determine content type: OCR text vs extracted text
                    content_type = "ocr" if txt_file.stem.endswith("_info") else "text"

                    documents.append({
                        "content": content,
                        "metadata": {
                            "document_name": document_name,
                            "page_number": page_number,
                            "content_type": content_type,
                            "source_file": txt_file.name,
                        }
                    })

        logger.info(f"Extracted {len(documents)} documents with metadata from {extracted_dir}")
        return documents

    @staticmethod
    def process_existing_images(extracted_dir: str):
        """
        Scans the extracted_data directory for images and runs OCR on them,
        saving the result as an _info.txt file.
        """
        extracted_path = Path(extracted_dir)
        if not extracted_path.exists():
            logger.error(f"Directory {extracted_dir} does not exist.")
            return

        import pytesseract
        from PIL import Image

        for img_path in extracted_path.rglob("*"):
            if img_path.is_file() and img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                info_file_path = img_path.with_name(img_path.stem + "_info.txt")
                if not info_file_path.exists():
                    logger.info(f"Running OCR on existing image: {img_path.name}")
                    try:
                        ocr_text = pytesseract.image_to_string(Image.open(img_path))
                        if ocr_text.strip():
                            with open(info_file_path, "w", encoding="utf-8") as f:
                                f.write(ocr_text)
                    except pytesseract.TesseractNotFoundError:
                        logger.error(f"Tesseract OCR not installed on the system. Skipping OCR.")
                        return # Exit early if Tesseract is missing
                    except Exception as e:
                        logger.error(f"OCR failed for {img_path.name}: {e}")

if __name__ == "__main__":
    # Process already extracted images first
    RAGUtils.process_existing_images(os.path.abspath("extracted_data"))
    
    # Or to start from scratch:
    # RAGUtils.extract_content_from_pdfs(
    #     source_dir=os.path.abspath("File Folder"),
    #     output_dir=os.path.abspath("extracted_data")
    # )
