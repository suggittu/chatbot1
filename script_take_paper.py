import os
import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# URL della pagina delle pubblicazioni di NaS.Inf
URL = "https://nas.dmi.unict.it/publications.html"
OUTPUT_DIR = "nas_papers_autometed3"

# Crea la cartella dove salvare i PDF se non esiste
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def pulisci_nome_file(testo):
    """
    Rimuove i caratteri non validi per i file di Windows (\ / : * ? " < > |)
    e accorcia il titolo se è troppo lungo.
    """
    # Rimuove i caratteri proibiti su Windows
    testo_pulito = re.sub(r'[\\/*?:"<>|]', "", testo)
    # Sostituisce spazi multipli o a capo con un singolo spazio
    testo_pulito = re.sub(r'\s+', ' ', testo_pulito).strip()
    # Taglia il titolo a 80 caratteri per evitare errori di percorso troppo lungo su Windows
    return testo_pulito[:80]

try:
    print(f"Download della pagina: {URL}...")
    response = requests.get(URL, headers=headers)
    response.raise_for_status()
    
    soup = BeautifulSoup(response.text, "html.parser")
    
    # Nel sito del DMI le pubblicazioni sono elencate dentro i tag <li> (list items)
    papers = soup.find_all("li")
    
    download_count = 0
    
    for paper in papers:
        # Estrae tutto il testo del blocco per usarlo come titolo del file
        testo_completo = paper.get_text()
        
        # Puliamo il testo per farlo diventare un nome di file valido
        titolo_file = pulisci_nome_file(testo_completo)
        if not titolo_file:
            continue
            
        # Trova tutti i collegamenti <a> SOLO dentro questo specifico paper
        links_dentro_paper = paper.find_all("a")
        
        for link in links_dentro_paper:
            link_text = link.get_text().strip().lower()
            
            # Controlla se il link contiene la parola "link" OPPURE "doi"
            if "Link" in link_text or "doi" in link_text:
                href = link.get("href")
                if not href:
                    continue
                    
                full_url = urljoin(URL, href)
                print(f"\nTrovato link valido per: \"{titolo_file}...\"")
                print(f"-> URL: {full_url}")
                
                try:
                    print("Tentativo di download...")
                    file_res = requests.get(full_url, headers=headers, timeout=15)
                    content_type = file_res.headers.get('Content-Type', '').lower()
                    
                    # Controlla se è un PDF
                    if "application/pdf" in content_type or full_url.lower().endswith(".pdf"):
                        download_count += 1
                        filename = f"{titolo_file}.pdf"
                        filepath = os.path.join(OUTPUT_DIR, filename)
                        
                        with open(filepath, "wb") as f:
                            f.write(file_res.content)
                        print(f"[OK] Salvato come: {filepath}")
                        
                        # Se ha scaricato con successo il PDF da questo paper, 
                        # passiamo al paper successivo senza cercare altri link nello stesso blocco
                        break 
                    else:
                        print("[INFO] Il link porta a una pagina web esterna (es. editore/paywall) e non direttamente al PDF.")
                        
                except Exception as e:
                    print(f"[ERRORE] Impossibile scaricare questo file: {e}")

    print(f"\nProcesso completato. File PDF scaricati con successo: {download_count}")

except Exception as e:
    print(f"Errore principale dello script: {e}")