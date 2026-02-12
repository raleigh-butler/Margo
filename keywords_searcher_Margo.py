import sys, os, json, csv
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydantic import BaseModel, Field
import PyPDF2

os.environ['LITELLM_LOG'] = 'DEBUG'
from litellm import completion 
import litellm
litellm.enable_json_schema_validation = True

# Configuration
PDF_FOLDER = "/Users/raleigh/Desktop/FIG/Margo/ALL_PDFS"
BATCH_SIZE = 20
MAX_WORKERS = 2  # Number of PDFs to process simultaneously
OUTPUT_CSV = "drug_resistance_analysis_results.csv"
MODEL_NAME = "gpt-4o-mini"

print(f"MODELNAME: {MODEL_NAME}")
print(f"BATCH SIZE: {BATCH_SIZE}")
print(f"MAX WORKERS: {MAX_WORKERS}")
print(f"OUTPUT FILE: {OUTPUT_CSV}")

class DocumentAnalysis(BaseModel):
    is_about_drug_resistance: bool = Field(description="Whether the document discusses drug resistance")
    is_about_resistant_bacteria: bool = Field(description="Whether the document discusses resistant bacteria")
    is_about_resistance_mechanisms: bool = Field(description="Whether the document discusses resistance mechanisms")
    drug_resistance_keywords: list[str] = Field(description="Keywords related to drug resistance if present, empty list if not present")
    resistant_bacteria_keywords: list[str] = Field(description="Keywords related to resistant bacteria if present, empty list if not present")
    resistance_mechanisms_keywords: list[str] = Field(description="Keywords related to resistance mechanisms if present, empty list if not present")
    confidence: int = Field(description="Confidence level from 0-100 that the analysis is accurate")

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF with error handling"""
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n"
                
        return text
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return None

def fallback_keyword_extraction(file_content):
    """Fallback regex-based keyword extraction"""
    import re
    
    result = {
        "is_about_drug_resistance": False,
        "is_about_resistant_bacteria": False,
        "is_about_resistance_mechanisms": False,
        "drug_resistance_keywords": [],
        "resistant_bacteria_keywords": [],
        "resistance_mechanisms_keywords": [],
        "confidence": 70
    }
    
    # Drug resistance related terms - UPDATED with new terms
    dr_terms = ["drug resistance", "antibiotic resistance", "antimicrobial resistance", "AMR", 
                "multidrug resistance", "MDR", "resistant", "resistance", "susceptible", 
                "sensitive", "phenotypes", "resistant phenotypes", "susceptibility", 
                "breakpoints", "MIC", "minimum inhibitory concentration", "resistance patterns", 
                "resistance profiles", "clinical resistance", "intermediate resistance",
                "antibiotic susceptibility", "antimicrobial susceptibility"]
    
    # Resistant bacteria related terms - UPDATED with new terms
    rb_terms = ["resistant bacteria", "antibiotic-resistant bacteria", "drug-resistant bacteria", 
                "resistant pathogens", "resistant strains", "MRSA", "VRE", "ESBL", 
                "carbapenem-resistant", "vancomycin-resistant", "methicillin-resistant", 
                "resistant isolates", "resistant organisms", "multi-drug resistant organisms",
                "antibiotic-resistant pathogens", "drug-resistant pathogens"]
    
    # Resistance mechanisms related terms - UPDATED with new terms
    rm_terms = ["beta-lactamase", "efflux pumps", "resistance genes", "resistance plasmids", 
                "horizontal gene transfer", "mutations", "mutation", "enzyme production", 
                "target modification", "permeability changes", "biofilm formation", 
                "integron", "integrons", "conjugative plasmids", "resistance determinants",
                "genetic elements", "mobile genetic elements"]
    
    # Extract terms from the document text
    for term in dr_terms:
        if re.search(r'\b' + re.escape(term) + r'\w*\b', file_content, re.IGNORECASE):
            if term.lower() not in [k.lower() for k in result["drug_resistance_keywords"]]:
                result["drug_resistance_keywords"].append(term)
                result["is_about_drug_resistance"] = True
    
    for term in rb_terms:
        if re.search(r'\b' + re.escape(term) + r'\w*\b', file_content, re.IGNORECASE):
            if term.lower() not in [k.lower() for k in result["resistant_bacteria_keywords"]]:
                result["resistant_bacteria_keywords"].append(term)
                result["is_about_resistant_bacteria"] = True
    
    for term in rm_terms:
        if re.search(r'\b' + re.escape(term) + r'\w*\b', file_content, re.IGNORECASE):
            if term.lower() not in [k.lower() for k in result["resistance_mechanisms_keywords"]]:
                result["resistance_mechanisms_keywords"].append(term)
                result["is_about_resistance_mechanisms"] = True
    
    return result

def analyze_pdf(pdf_path):
    """Analyze a single PDF for drug resistance keywords"""
    print(f"Processing: {pdf_path.name}")
    
    # Extract text
    file_content = extract_text_from_pdf(pdf_path)
    if not file_content:
        return {
            "filename": pdf_path.name,
            "status": "failed_extraction",
            "error": "Could not extract text from PDF"
        }
    
    # Truncate if text is very long
    max_chars = 100000
    if len(file_content) > max_chars:
        file_content = file_content[:max_chars] + "... [content truncated]"
    
    prompt = """
Extract ALL keywords and phrases related to drug resistance, antimicrobial resistance, and drug-resistant bacteria from this document.

The document is about antimicrobial resistance - extract ALL relevant terms.

For each category, list ALL terms that appear in the document, including:
- For drug resistance: drug resistance, antibiotic resistance, antimicrobial resistance, AMR, multidrug resistance, MDR, resistant, resistance, susceptible, sensitive, phenotypes, resistant phenotypes, susceptibility, breakpoints, MIC, resistance patterns, resistance profiles, clinical resistance, intermediate resistance, etc.
- For resistant bacteria: drug-resistant bacteria, antibiotic-resistant bacteria, resistant pathogens, resistant strains, MRSA, VRE, carbapenem-resistant, ESBL, vancomycin-resistant, methicillin-resistant, resistant isolates, resistant organisms, etc.
- For resistance mechanisms: beta-lactamase, efflux pumps, resistance genes, resistance plasmids, horizontal gene transfer, mutations, enzyme production, target modification, biofilm formation, integrons, conjugative plasmids, etc.

Format your response as a simple JSON object with these fields:
{{
  "is_about_drug_resistance": true,
  "is_about_resistant_bacteria": true,
  "is_about_resistance_mechanisms": true/false,
  "drug_resistance_keywords": ["list", "of", "all", "found", "terms"],
  "resistant_bacteria_keywords": ["list", "of", "all", "found", "terms"],
  "resistance_mechanisms_keywords": ["list", "of", "all", "found", "terms"],
  "confidence": 95
}}

IMPORTANT: 
1. The document definitely contains drug resistance and antimicrobial resistance terms.
2. Extract EVERY relevant term, even if mentioned only once.
3. Return ONLY the JSON object, nothing else.

<DOCUMENT>
{content}
</DOCUMENT>
""".format(content=file_content)

    try:
        # Make API call
        response = completion(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt + "\n\nPlease respond ONLY with a valid JSON object."}],
            max_tokens=4096,
            temperature=0.0,
        )
        
        content = response.choices[0].message.content
        
        if content is None or content.strip() == "":
            print(f"  -> Model returned empty response, using fallback extraction")
            result = fallback_keyword_extraction(file_content)
        else:
            # Parse JSON response
            try:
                if content.strip().startswith("```") and "```" in content:
                    json_content = content.split("```")[1]
                    if json_content.startswith("json\n"):
                        json_content = json_content[5:]
                    if "```" in json_content:
                        json_content = json_content.split("```")[0]
                    result = json.loads(json_content)
                else:
                    result = json.loads(content)
                
                # Ensure all required fields exist
                required_fields = ["drug_resistance_keywords", "resistant_bacteria_keywords", "resistance_mechanisms_keywords"]
                for field in required_fields:
                    if field not in result or result[field] is None:
                        result[field] = []
                
                print(f"  -> Successfully extracted {len(result['drug_resistance_keywords'])} + {len(result['resistant_bacteria_keywords'])} + {len(result['resistance_mechanisms_keywords'])} keywords")
                
            except json.JSONDecodeError as e:
                print(f"  -> JSON parse error, using fallback extraction")
                result = fallback_keyword_extraction(file_content)
        
        # Add metadata
        result["filename"] = pdf_path.name
        result["status"] = "success"
        return result
        
    except Exception as e:
        print(f"  -> API call failed: {e}, using fallback extraction")
        result = fallback_keyword_extraction(file_content)
        result["filename"] = pdf_path.name
        result["status"] = "fallback"
        return result

def save_results_to_csv(results, output_file):
    """Save results to CSV file"""
    if not results:
        print("No results to save.")
        return
    
    fieldnames = [
        "filename", "status", "is_about_drug_resistance", "is_about_resistant_bacteria", 
        "is_about_resistance_mechanisms", "confidence", "total_keywords",
        "drug_resistance_keywords", "resistant_bacteria_keywords", "resistance_mechanisms_keywords"
    ]
    
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for result in results:
            # Calculate total keywords
            dr_count = len(result.get("drug_resistance_keywords", []))
            rb_count = len(result.get("resistant_bacteria_keywords", []))
            rm_count = len(result.get("resistance_mechanisms_keywords", []))
            
            row = {
                "filename": result.get("filename", ""),
                "status": result.get("status", ""),
                "is_about_drug_resistance": result.get("is_about_drug_resistance", False),
                "is_about_resistant_bacteria": result.get("is_about_resistant_bacteria", False),
                "is_about_resistance_mechanisms": result.get("is_about_resistance_mechanisms", False),
                "confidence": result.get("confidence", 0),
                "total_keywords": dr_count + rb_count + rm_count,
                "drug_resistance_keywords": "; ".join(result.get("drug_resistance_keywords", [])),
                "resistant_bacteria_keywords": "; ".join(result.get("resistant_bacteria_keywords", [])),
                "resistance_mechanisms_keywords": "; ".join(result.get("resistance_mechanisms_keywords", []))
            }
            writer.writerow(row)
    
    print(f"\nResults saved to {output_file}")

def main():
    # Check if PDF folder exists
    pdf_folder = Path(PDF_FOLDER)
    if not pdf_folder.exists():
        print(f"ERROR: PDF folder not found: {PDF_FOLDER}")
        print("Please update the PDF_FOLDER variable with the correct path.")
        sys.exit(1)
    
    # Get all PDF files
    pdf_files = list(pdf_folder.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {PDF_FOLDER}")
        sys.exit(1)
    
    print(f"Found {len(pdf_files)} PDF files")
    
    # Process in batches
    all_results = []
    total_batches = (len(pdf_files) + BATCH_SIZE - 1) // BATCH_SIZE
    
    for batch_num in range(total_batches):
        start_idx = batch_num * BATCH_SIZE
        end_idx = min(start_idx + BATCH_SIZE, len(pdf_files))
        batch_files = pdf_files[start_idx:end_idx]
        
        print(f"\n{'='*60}")
        print(f"BATCH {batch_num + 1}/{total_batches} - Processing files {start_idx + 1}-{end_idx}")
        print(f"{'='*60}")
        
        batch_results = []
        
        # Process PDFs in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all PDF processing jobs
            future_to_pdf = {executor.submit(analyze_pdf, pdf_file): pdf_file for pdf_file in batch_files}
            
            # Collect results as they complete
            for i, future in enumerate(as_completed(future_to_pdf), 1):
                pdf_file = future_to_pdf[future]
                try:
                    result = future.result()
                    batch_results.append(result)
                    print(f"\n[{i}/{len(batch_files)}] Completed: {pdf_file.name}")
                except Exception as e:
                    print(f"\n[{i}/{len(batch_files)}] Failed: {pdf_file.name} - {e}")
                    # Add failed result
                    batch_results.append({
                        "filename": pdf_file.name,
                        "status": "failed",
                        "error": str(e)
                    })
        
        all_results.extend(batch_results)
        
        # Save intermediate results after each batch
        intermediate_file = f"batch_{batch_num + 1}_results.csv"
        save_results_to_csv(batch_results, intermediate_file)
        print(f"Batch {batch_num + 1} results saved to {intermediate_file}")
        
        # Brief pause between batches (reduced from 5 seconds)
        if batch_num < total_batches - 1:
            print(f"\nPausing 1 second before next batch...")
            time.sleep(0.2)
    
    # Save final combined results
    save_results_to_csv(all_results, OUTPUT_CSV)
    
    # Print summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Total PDFs processed: {len(all_results)}")
    
    success_count = sum(1 for r in all_results if r.get("status") == "success")
    fallback_count = sum(1 for r in all_results if r.get("status") == "fallback")
    failed_count = sum(1 for r in all_results if r.get("status") in ["failed_extraction", "failed"])
    
    print(f"Successful API extractions: {success_count}")
    print(f"Fallback extractions: {fallback_count}")
    print(f"Failed extractions: {failed_count}")
    
    relevant_count = sum(1 for r in all_results if r.get("is_about_drug_resistance") or r.get("is_about_resistant_bacteria"))
    print(f"PDFs with drug resistance content: {relevant_count}")
    
    print(f"\nFinal results saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()