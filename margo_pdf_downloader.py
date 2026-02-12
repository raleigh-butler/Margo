import requests
import json
import time
import os
import re
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.parse import urljoin, urlparse
import csv

class PubMedPDFDownloader:
    """Simplified PubMed PDF downloader focusing on open access papers."""
    
    def __init__(self, output_dir="pdfs", delay=1.0):
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.delay = delay  # Increased rate limiting
        self.session = requests.Session()
        
        # Set user agent to avoid blocks
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # Disable proxy checking to avoid macOS proxy issues
        self.session.trust_env = False
        
        # Track results
        self.results = []
        self.retry_count = 3  # Number of retries for failed requests
    
    def clean_filename(self, text, max_length=100):
        """Create a clean filename from text."""
        # Remove invalid characters
        text = re.sub(r'[<>:"/\\|?*]', '', text)
        text = re.sub(r'\s+', '_', text.strip())
        return text[:max_length]
    
    def get_paper_metadata(self, pmid):
        """Get paper metadata from PubMed with retry logic."""
        for attempt in range(self.retry_count):
            try:
                time.sleep(self.delay)
                
                url = f"{self.base_url}/efetch.fcgi"
                params = {
                    'db': 'pubmed',
                    'id': pmid,
                    'retmode': 'xml'
                }
                
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                
                root = ET.fromstring(response.text)
                article = root.find('.//Article')
                
                if article is None:
                    return None
                
                # Extract basic info
                title_elem = article.find('./ArticleTitle')
                title = title_elem.text if title_elem is not None else f"PMID_{pmid}"
                
                # Get authors (first author only for filename)
                author_elem = article.find('.//AuthorList/Author/LastName')
                first_author = author_elem.text if author_elem is not None else "Unknown"
                
                # Get year
                year_elem = article.find('.//Journal/JournalIssue/PubDate/Year')
                year = year_elem.text if year_elem is not None else "Unknown"
                
                # Get DOI
                doi_elem = article.find('.//ArticleId[@IdType="doi"]')
                doi = doi_elem.text if doi_elem is not None else None
                
                return {
                    'pmid': pmid,
                    'title': title,
                    'first_author': first_author,
                    'year': year,
                    'doi': doi
                }
                
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 500 and attempt < self.retry_count - 1:
                    wait_time = (attempt + 1) * 2  # Exponential backoff
                    print(f"  Server error, retrying in {wait_time}s... (attempt {attempt + 1})")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"Error getting metadata for PMID {pmid}: {e}")
                    return None
            except Exception as e:
                if attempt < self.retry_count - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"  Error, retrying in {wait_time}s... (attempt {attempt + 1})")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"Error getting metadata for PMID {pmid}: {e}")
                    return None
        
        return None
    
    def check_pmc_availability(self, pmid):
        """Check if paper is available in PMC (PubMed Central)."""
        try:
            time.sleep(self.delay)
            
            url = f"{self.base_url}/elink.fcgi"
            params = {
                'dbfrom': 'pubmed',
                'db': 'pmc',
                'id': pmid,
                'retmode': 'xml'
            }
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            root = ET.fromstring(response.text)
            pmc_id = root.find('.//Link/Id')
            
            if pmc_id is not None:
                return pmc_id.text
            return None
            
        except Exception as e:
            print(f"Error checking PMC for PMID {pmid}: {e}")
            return None
    
    def download_from_pmc(self, pmc_id, filename):
        """Download PDF from PMC with multiple URL attempts."""
        pdf_urls = [
            f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/pdf/",
            f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/pdf/{filename}.pdf",
            f"https://europepmc.org/articles/PMC{pmc_id}?pdf=render"
        ]
        
        for url in pdf_urls:
            try:
                time.sleep(self.delay)
                response = self.session.get(url, timeout=60)
                
                if response.status_code == 200:
                    content_type = response.headers.get('content-type', '').lower()
                    if 'pdf' in content_type or len(response.content) > 10000:  # Assume large content is PDF
                        filepath = self.output_dir / f"{filename}.pdf"
                        with open(filepath, 'wb') as f:
                            f.write(response.content)
                        return True, "PMC"
                
            except Exception as e:
                continue
        
        return False, "PMC PDF not accessible"
    
    def try_doi_download(self, doi, filename):
        """Try to download PDF using DOI (often redirects to publisher)."""
        if not doi:
            return False, "No DOI"
        
        try:
            # Try Sci-Hub (controversial but often used for research)
            scihub_urls = [
                f"https://sci-hub.se/{doi}",
                f"https://sci-hub.st/{doi}"
            ]
            
            for scihub_url in scihub_urls:
                try:
                    time.sleep(self.delay)
                    response = self.session.get(scihub_url, timeout=30, allow_redirects=True)
                    
                    # Look for PDF link in the response
                    if 'pdf' in response.headers.get('content-type', '').lower():
                        filepath = self.output_dir / f"{filename}.pdf"
                        with open(filepath, 'wb') as f:
                            f.write(response.content)
                        return True, "Sci-Hub"
                    
                except:
                    continue
            
            return False, "No open access via DOI"
            
        except Exception as e:
            return False, f"DOI download error: {e}"
    
    def download_single_paper(self, pmid):
        """Download a single paper by PMID."""
        print(f"Processing PMID: {pmid}")
        
        # Get metadata
        metadata = self.get_paper_metadata(pmid)
        if not metadata:
            result = {'pmid': pmid, 'status': 'failed', 'reason': 'No metadata available'}
            self.results.append(result)
            return result
        
        # Create filename
        filename = self.clean_filename(
            f"{metadata['first_author']}_{metadata['year']}_{pmid}"
        )
        
        # Check if already downloaded
        filepath = self.output_dir / f"{filename}.pdf"
        if filepath.exists():
            print(f"  Already downloaded: {filename}.pdf")
            result = {
                'pmid': pmid,
                'title': metadata['title'],
                'status': 'already_exists',
                'filename': f"{filename}.pdf"
            }
            self.results.append(result)
            return result
        
        # Safely print title
        title_display = metadata['title'][:80] if metadata['title'] else "No title"
        print(f"  Title: {title_display}...")
        
        # Try PMC first (most reliable for open access)
        pmc_id = self.check_pmc_availability(pmid)
        if pmc_id:
            print(f"  Found in PMC: PMC{pmc_id}")
            success, source = self.download_from_pmc(pmc_id, filename)
            if success:
                print(f"  ✓ Downloaded from {source}: {filename}.pdf")
                result = {
                    'pmid': pmid,
                    'title': metadata['title'],
                    'status': 'success',
                    'source': source,
                    'filename': f"{filename}.pdf"
                }
                self.results.append(result)
                return result
            else:
                print(f"  PMC access failed: {source}")
        
        # Try DOI-based download
        if metadata['doi']:
            print(f"  Trying DOI: {metadata['doi']}")
            success, source = self.try_doi_download(metadata['doi'], filename)
            if success:
                print(f"  ✓ Downloaded from {source}: {filename}.pdf")
                result = {
                    'pmid': pmid,
                    'title': metadata['title'],
                    'status': 'success',
                    'source': source,
                    'filename': f"{filename}.pdf"
                }
                self.results.append(result)
                return result
        
        # No PDF found
        print(f"  ✗ No open access PDF found")
        result = {
            'pmid': pmid,
            'title': metadata['title'],
            'status': 'failed',
            'reason': 'No open access PDF available'
        }
        self.results.append(result)
        return result
    
    def download_from_list(self, pmid_list, batch_size=50):
        """Download PDFs for a list of PMIDs in batches."""
        print(f"Starting download of {len(pmid_list)} papers in batches of {batch_size}...")
        print(f"Output directory: {self.output_dir.absolute()}")
        
        # Split into batches
        batches = [pmid_list[i:i + batch_size] for i in range(0, len(pmid_list), batch_size)]
        print(f"Split into {len(batches)} batches")
        
        overall_successful = 0
        overall_failed = 0
        
        for batch_num, batch in enumerate(batches, 1):
            print(f"\n{'='*60}")
            print(f"BATCH {batch_num}/{len(batches)} - Processing {len(batch)} papers")
            print(f"{'='*60}")
            
            batch_successful = 0
            batch_failed = 0
            
            for i, pmid in enumerate(batch, 1):
                print(f"\n[Batch {batch_num}, {i}/{len(batch)}]", end=" ")
                
                result = self.download_single_paper(str(pmid).strip())
                
                if result['status'] in ['success', 'already_exists']:
                    batch_successful += 1
                    overall_successful += 1
                else:
                    batch_failed += 1
                    overall_failed += 1
            
            print(f"\nBatch {batch_num} complete: {batch_successful} successful, {batch_failed} failed")
            
            # Longer pause between batches to be extra nice to the API
            if batch_num < len(batches):
                print(f"Waiting 10 seconds before next batch...")
                time.sleep(10)
        
        print(f"\n{'='*60}")
        print(f"ALL BATCHES COMPLETE!")
        print(f"Overall successful: {overall_successful}")
        print(f"Overall failed: {overall_failed}")
        print(f"Total processed: {len(pmid_list)}")
        print(f"{'='*60}")
        
        return self.results
    
    def download_batch_interactive(self, pmid_list, batch_size=50):
        """Interactive batch download with user control."""
        batches = [pmid_list[i:i + batch_size] for i in range(0, len(pmid_list), batch_size)]
        
        print(f"Ready to download {len(pmid_list)} papers in {len(batches)} batches of {batch_size}")
        print(f"Output directory: {self.output_dir.absolute()}")
        
        for batch_num, batch in enumerate(batches, 1):
            print(f"\n{'='*50}")
            print(f"Batch {batch_num}/{len(batches)} ready ({len(batch)} papers)")
            print(f"PMIDs: {batch[:5]}{'...' if len(batch) > 5 else ''}")
            print(f"{'='*50}")
            
            choice = input(f"Download batch {batch_num}? (y/n/q to quit): ").lower()
            
            if choice == 'q':
                print("Stopping download.")
                break
            elif choice != 'y':
                print(f"Skipping batch {batch_num}")
                continue
            
            # Process this batch
            batch_successful = 0
            batch_failed = 0
            
            for i, pmid in enumerate(batch, 1):
                print(f"\n[Batch {batch_num}, {i}/{len(batch)}]", end=" ")
                
                result = self.download_single_paper(str(pmid).strip())
                
                if result['status'] in ['success', 'already_exists']:
                    batch_successful += 1
                else:
                    batch_failed += 1
            
            print(f"\nBatch {batch_num} complete: {batch_successful} successful, {batch_failed} failed")
            
            # Show progress so far
            total_successful = sum(1 for r in self.results if r['status'] in ['success', 'already_exists'])
            total_processed = len(self.results)
            print(f"Overall progress: {total_successful}/{total_processed} successful")
        
        return self.results

    def save_report(self, filename="download_report.csv"):
        """Save download results to CSV."""
        if not self.results:
            print("No results to save")
            return
        
        filepath = self.output_dir / filename
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['pmid', 'title', 'status', 'source', 'filename', 'reason'])
            writer.writeheader()
            writer.writerows(self.results)
        
        print(f"Report saved: {filepath}")

def main():
    """Main function with batch processing options."""
    
    # Your deduplicated PMID list
    pmid_list = [
        "24787619", "25713745", "30346947", "25936611", "28321207", "26686880", 
        "28389536", "29229636", "25038069", "24449752", "28096418", "26601852", 
        "29674744", "24957517", "23644493", "24916661", "21273480", "30280646", 
        "24639510", "25378573", "26935729", "25960343", "28333355", "25780762", 
        "29523496", "30401778", "28369261", "24462211", "27638945", "28864030", 
        "29729180", "23158674", "28785112", "27575582", "28751886", "30082724", 
        "28348844", "22863732", "23943759", "25903077", "28720578", "26824943", 
        "25367914", "25487793", "29182725", "29678910", "28512093", "24030491", 
        "27381390", "28177070", "28223459", "28679748", "27669519", "29282103", 
        "27432456", "30550564", "27572446", "26135860", "26769896", "24277043", 
        "27965630", "26982594", "27005572", "30092762", "30391557", "28118859", 
        "30425152", "28103259", "22914622", "29301885", "28483962", "25712531", 
        "28819111", "26781915", "28784677", "27993845", "29617860", "26142410", 
        "27432602", "27713836", "26116186", "27458211", "26519386", "30393188", 
        "30696529", "26954687", "27530852", "29701830", "29553335", "26135871", 
        "27852675", "30226176", "29211819", "29951045", "30148698", "29112974", 
        "27617169", "30809212", "31479500", "25957384", "29487865", "30400810", 
        "31053578", "29977533", "27228329", "31166889", "29463654", "26974227", 
        "31266463", "31038449", "30778540", "30425150", "28893775", "27965456", 
        "30574557", "31243306", "31196809", "31003929", "25101644", "28073968", 
        "31315959", "28591819", "31243079", "31208076", "29295910", "27284091", 
        "28137797", "31665255", "30939107", "31477167", "29133554", "31665304", 
        "31645551", "31513580", "31358980", "30063202", "29882175", "29247013", 
        "32122596", "28137933", "28704546", "31941492", "27067331", "31222015", 
        "31307955", "32010104", "31594927", "31504566", "31921015", "27208899", 
        "27322919", "31440216", "32091356", "31950026", "29439754", "28348832", 
        "32006709", "31107206", "28962028", "32122581", "32234123", "32457240", 
        "29017452", "25267672", "29431605", "29326013", "28137812", "31727718", 
        "30530517", "28961916", "29149094", "32205351", "31530672", "31866986", 
        "28362945", "27312688", "30615105", "31086182", "32025709", "32048461", 
        "30510172", "28531208", "31642700", "29377579", "31494305", "31488838", 
        "32829411", "31537784", "27530812", "30843063", "30181247", "24082120", 
        "26370680", "29069323", "28348846", "30787414", "29340588", "33298160", 
        "31253105", "31028029", "30177740", "33246485", "33180013", "30659188", 
        "31996449", "32602459", "33785063", "29216342", "28961934", "33416461", 
        "31943013", "32513803", "33188415", "31358985", "30103826", "31474962", 
        "32122900", "30988144", "34465301", "30455227", "32938741", "33092694", 
        "35544076", "29547094", "34659144", "30373719", "28205635", "24464101", 
        "34515028", "30107587", "28931025", "34485958", "33915285", "33349664", 
        "27483136", "33502303", "34463568", "34647862", "31220112", "29654279", 
        "34493269", "33293382", "34745054", "35425984", "31424550", "30663951", 
        "25733508", "32422315", "35038926", "35038924", "33593430", "31455657", 
        "33658988", "28961857", "34693903", "31849911", "34858870", "34424048", 
        "35756053", "32780112", "35880764", "34871091", "34589061", "36363724", 
        "34907895", "29723570", "35189301", "33245688", "36450777", "35544262", 
        "30127495", "35861536", "35378228", "36473954", "32408565", "35944070", 
        "31107229", "35260883", "33239092", "31010866", "35916524", "34762732", 
        "36916881", "36190424", "35651495", "36801013", "36165686", "35731173", 
        "35156028", "34662197", "34570642", "37676032", "36961484", "35344544", 
        "37327220", "37316492", "37549252", "34935048", "35404783", "37823632", 
        "32066506", "34819373", "36208202", "37874301", "38052776", "35178041", 
        "37987646", "37703880", "29255729", "28827421", "35467371", "31235623", 
        "30803976", "29350141", "34370659", "35814688", "32711478", "37882512", 
        "37642647", "35283332", "26817488", "36026470", "35321470", "34850837", 
        "34850835", "33846529", "33692199", "38334384", "35907429", "35465240", 
        "32091369", "38751093", "38387472", "33900387", "37737628", "38219757", 
        "38182559", "38996496", "38219758", "36151458", "34100643", "31471308", 
        "30898881", "33106672", "30863844", "31516698", "33285218", "32862830", 
        "31332078", "27527616", "26230489", "36206776", "30576392", "32127598", 
        "23233485", "30219855", "33581494", "37409958", "39658567", "37770747", 
        "34733267", "31768064", "28100596", "35985351", "38015202", "33200978", 
        "39234218", "36735316", "39800082", "39508718", "38637822"
    ]
    
    print("PubMed PDF Downloader - Batch Mode")
    print(f"Total PMIDs to process: {len(pmid_list)}")
    
    # Choose processing mode
    print("\nSelect mode:")
    print("1. Automatic batch processing (50 papers per batch)")
    print("2. Interactive batch processing (ask before each batch)")
    print("3. Test with first 10 papers only")
    
    choice = input("Enter choice (1-3): ").strip()
    
    # Create downloader with conservative settings
    downloader = PubMedPDFDownloader(output_dir="downloaded_pdfs", delay=1.5)
    
    if choice == "3":
        print("\nTesting with first 10 papers...")
        test_list = pmid_list[:10]
        results = downloader.download_from_list(test_list, batch_size=10)
    elif choice == "2":
        results = downloader.download_batch_interactive(pmid_list, batch_size=50)
    else:
        results = downloader.download_from_list(pmid_list, batch_size=50)
    
    # Save report
    downloader.save_report()
    
    # Print final summary
    successful = sum(1 for r in results if r['status'] in ['success', 'already_exists'])
    print(f"\nFinal summary: {successful}/{len(results)} papers obtained")
    print(f"Report saved to: {downloader.output_dir}/download_report.csv")

if __name__ == "__main__":
    main()