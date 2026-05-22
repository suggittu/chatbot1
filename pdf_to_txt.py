import os
import re
from pypdf import PdfReader

# Cartelle di origine e destinazione
INPUT_DIR = "nas_papers"
OUTPUT_DIR = "nas_papers_txt"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def pulisci_testo(testo_grezzo):
    """
    Sana i difetti tipici dell'estrazione testo da PDF (trattini di sillabazione,
    spazi multipli, ritorni a capo spezzati).
    """
    # 1. Ricollega le parole spezzate a fine riga (es. com- \n puter -> computer)
    testo = re.sub(r'(\w+)-\n\s*(\w+)', r'\1\2', testo_grezzo)
    
    # 2. Sostituisce i singoli ritorni a capo con uno spazio (unisce i paragrafi interrotti)
    # ma mantiene i doppi ritorni a capo (che indicano un vero nuovo paragrafo)
    testo = re.sub(r'(?<!\n)\n(?!\n)', ' ', testo)
    
    # 3. Rimuove spazi bianchi multipli, tabulazioni e strani spazi vuoti
    testo = re.sub(r'[ \t]+', ' ', testo)
    
    # 4. Rimuove righe di controllo o sequenze di caratteri ASCII non stampabili
    testo = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', testo)
    
    return testo.strip()

# Elenca tutti i file nella cartella dei PDF
if not os.path.exists(INPUT_DIR):
    print(f"Errore: la cartella '{INPUT_DIR}' non esiste. Esegui prima lo script di download!")
    exit()

pdf_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith('.pdf')]
print(f"Trovati {len(pdf_files)} file PDF da elaborare.\n")

for index, pdf_name in enumerate(pdf_files, 1):
    pdf_path = os.path.join(INPUT_DIR, pdf_name)
    txt_name = pdf_name.rsplit('.', 1)[0] + ".txt"
    txt_path = os.path.join(OUTPUT_DIR, txt_name)
    
    print(f"[{index}/{len(pdf_files)}] Analisi di: {pdf_name}...")
    
    try:
        reader = PdfReader(pdf_path)
        testo_completo_paper = []
        
        # Estrae il testo pagina per pagina
        for num_pagina, pagina in enumerate(reader.pages):
            testo_pagina = pagina.extract_text()
            if testo_pagina:
                testo_completo_paper.append(testo_pagina)
        
        # Unisce il testo di tutte le pagine e lo passa al filtro di pulizia
        testo_grezzo_unito = "\n".join(testo_completo_paper)
        testo_pulito = pulisci_testo(testo_grezzo_unito)
        
        # Salva il risultato in un file di testo in formato UTF-8 (per accentate e simboli)
        with open(txt_path, "w", encoding="utf-8") as f_out:
            f_out.write(testo_pulito)
            
        print(f"-> Estratto e salvato in: {txt_path}")
        
    except Exception as e:
        print(f"-> [ERRORE] Impossibile leggere il file {pdf_name}: {e}")

print("\nParsing completato! Trovi tutti i testi puliti nella cartella 'nas_papers_txt'.")