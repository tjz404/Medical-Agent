import os
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions, 
    TableFormerMode, 
    RapidOcrOptions, 
    smolvlm_picture_description
)
from docling.document_converter import DocumentConverter, PdfFormatOption

class MedicalDocParser:
    """
    Handles parsing of medical research documents using docling.
    """
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.logger.info("Medical Document Parser initialized!")

    def parse_document(
            self,
            document_path: str,
            output_dir: str,
            image_resolution_scale: float = 1.0,
            do_ocr: bool = False,
            do_tables: bool = True,
            do_formulas: bool = False,
            do_picture_desc: bool = False
        ) -> Tuple[Any, List[str]]:
        """
        Parse the document and extract structured content and images.
        
        Args:
            document_path: Path to the document to parse
            output_dir: Directory to save extracted images
            image_resolution_scale: Resolution scale for extracted images
            do_ocr: Enable OCR processing
            do_tables: Enable table structure extraction
            do_formulas: Enable formula enrichment
            do_picture_desc: Enable picture description generation
            
        Returns:
            Tuple containing (parsed_document, list_of_image_paths)
        """
        # Create output directory if it doesn't exist
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        
        # Configure pipeline options
        pipeline_options = PdfPipelineOptions(
            generate_page_images=False,
            generate_picture_images=True,
            images_scale=image_resolution_scale,
            do_ocr=do_ocr,
            do_table_structure=do_tables,
            do_formula_enrichment=do_formulas,
            do_picture_description=do_picture_desc
        )
        if artifacts_path := os.getenv("DOCLING_ARTIFACTS_PATH"):
            pipeline_options.artifacts_path = Path(artifacts_path)
        
        # Set table structure mode
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST
        
        # Initialize document converter
        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
        )
        
        # Convert document
        conversion_res = converter.convert(document_path)
        
        # Extract images for summarization
        images = []
        for picture_counter, picture in enumerate(conversion_res.document.pictures):
            image = picture.image
            if image:
                images.append(str(image.uri))
                if image.pil_image:
                    image.pil_image.save(
                        output_dir_path / f"{conversion_res.input.file.stem}-picture-{picture_counter}.png",
                        "PNG",
                    )
        
        return conversion_res.document, images
