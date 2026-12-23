#!/usr/bin/env python3
"""Padroniza o dataset unificado EyePACS/APTOS/Messidor no mesmo formato do
HCPA e do DDR: recorte+resize a 299px e rotulo binario.

Contexto (auditoria de 2026-08-03)
----------------------------------
O zip baixado traz DOIS datasets:
  augmented_resized_V2 (143.669) = base + copias sinteticas das classes 1-4
  dr_unified_v2        ( 92.501) = o base

Usamos o BASE. Augmentation e' feita em tempo de treino nas 8 abordagens; embutida
no dataset ela distorceria prevalencia, img/s e J/imagem, quebrando a comparacao
com HCPA e DDR.

Mesmo o base vem contaminado, e por isso este script:
  - DESCARTA os 1.857 arquivos com sufixo '-GF' (copias aumentadas; aparecem so
    nas classes 1-4, nunca na 0, e 620 delas estao num split diferente do
    original, o que seria vazamento direto);
  - IGNORA os splits fornecidos. 14.244 dos 43.565 pacientes (33%) aparecem em
    mais de um split. O split e' refeito por paciente pelo split_manifest.py.

Entrada : <raw>/dr_unified_v2/dr_unified_v2/<split>/<classe 0-4>/<nome>.jpg
Saida   : <out>/<nome>.jpg (299px)  +  <out>/manifest.csv

manifest.csv: imagem,retinopatia,grupo
  grupo = id do paciente quando o nome e' <id>_<left|right> (parte EyePACS);
          para os nomes em hash (APTOS/Messidor, sem id de paciente) o grupo e'
          o proprio nome, ou seja cada imagem e' seu proprio grupo.

Uso:
    python3 tools/prepare_eyepacs_dataset.py \
        --raw data/eyepacs_raw --out data/eyepacs_processed
"""
import argparse
import concurrent.futures
import os
import re
import sys
import time

HCPA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HCPA, "tensorflow_opt"))
from lib.preprocess import resize_and_center_fundus  # noqa: E402

DIAMETER = 299
# Mesma convencao do HCPA e do DDR: {0,1} nao referenciavel, {2,3,4} referenciavel.
BIN = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1}
PATIENT_RE = re.compile(r"^(\d+)_(left|right)$")

OUT = None  # preenchido em main(); os workers herdam por fork


def work(task):
    path, fn = task
    try:
        if resize_and_center_fundus(save_path=OUT, image_paths=[path],
                                    diameter=DIAMETER, verbosity=0) != 1:
            return fn
    except Exception as e:
        sys.stderr.write(f"\n{fn}: {e}\n")
        return fn
    return None


def collect(raw):
    """Varre a arvore extraida e devolve [(caminho, nome, rotulo_binario)]."""
    root = os.path.join(raw, "dr_unified_v2", "dr_unified_v2")
    if not os.path.isdir(root):
        sys.exit(f"nao encontrei {root}")
    out, skipped_gf, seen = [], 0, {}
    for split in sorted(os.listdir(root)):
        sd = os.path.join(root, split)
        if not os.path.isdir(sd):
            continue
        for cls in sorted(os.listdir(sd)):
            cd = os.path.join(sd, cls)
            if not os.path.isdir(cd) or not cls.isdigit():
                continue
            lab = BIN[int(cls)]
            for fn in sorted(os.listdir(cd)):
                if not fn.lower().endswith(".jpg"):
                    continue
                stem = fn[:-4]
                # As copias aumentadas aparecem em DUAS formas, e as duas tem o
                # original tambem presente no dataset:
                #   <nome>-GF   1.857 arquivos, so nas classes 1-4 (minoria)
                #   GF-<nome>   1.805 arquivos, so na classe 0
                # Tratar apenas o sufixo deixa 1.805 duplicatas passarem, e como
                # a copia e o original viram GRUPOS distintos no split, 1.005
                # delas caem em splits diferentes = vazamento direto.
                if stem.endswith("-GF") or stem.startswith("GF-"):
                    skipped_gf += 1
                    continue
                # O mesmo nome nao deveria aparecer em dois splits/classes; se
                # aparecer, fica a primeira ocorrencia e avisamos.
                if stem in seen:
                    sys.stderr.write(f"aviso: nome repetido {fn} "
                                     f"({seen[stem]} e {split}/{cls}); mantida a 1a\n")
                    continue
                seen[stem] = f"{split}/{cls}"
                out.append((os.path.join(cd, fn), fn, lab))
    print(f"- coletadas {len(out)} imagens | descartadas copias GF: {skipped_gf}")

    # Rede de seguranca em O(n): para cada nome, remove os marcadores de aumento
    # conhecidos e verifica se o "nucleo" resultante e' outro nome do conjunto.
    # (A versao ingenua, comparando todos os pares, e' O(n^2) e nao termina para
    # ~90 mil nomes.)
    stems = {os.path.splitext(fn)[0] for _, fn, _ in out}
    dup = []
    for s in stems:
        for core in (s[3:] if s.startswith("GF-") else None,
                     s[:-3] if s.endswith("-GF") else None):
            if core and core in stems:
                dup.append(s)
    if dup:
        sys.exit(f"ainda ha {len(dup)} nomes que sao variantes de outros, "
                 f"ex: {sorted(dup)[:5]}")
    return out


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="dir onde o zip foi extraido")
    ap.add_argument("--out", required=True, help="dir de saida das imagens 299px")
    ap.add_argument("--skip-preprocess", action="store_true",
                    help="so regera o manifest.csv, reusando as imagens ja processadas")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    OUT = os.path.abspath(args.out)
    os.makedirs(OUT, exist_ok=True)
    items = collect(os.path.abspath(args.raw))

    failed = set()
    if args.skip_preprocess:
        have = set(os.listdir(OUT))
        missing = [fn for _, fn, _ in items if fn not in have]
        # Imagens ausentes sao as que falharam no preprocess original (o
        # resize_and_center_fundus nao achou o contorno do fundo). Elas nao vao
        # para o manifesto, igual ao caminho normal. So aborta se sumiu muita
        # coisa, o que indicaria diretorio errado e nao falha pontual.
        if len(missing) > 0.01 * len(items):
            sys.exit(f"--skip-preprocess: faltam {len(missing)} de {len(items)} "
                     f"imagens ({100.0*len(missing)/len(items):.1f}%), ex: {missing[:3]}. "
                     f"Diretorio errado? Rode sem a flag.")
        failed.update(missing)
        print(f"- preprocess pulado: {len(items)-len(missing)} imagens presentes, "
              f"{len(missing)} ausentes (falhas do preprocess original)")
    else:
        t0, n = time.time(), len(items)
        tasks = [(p, fn) for p, fn, _ in items]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(work, tasks, chunksize=16), 1):
                if r is not None:
                    failed.add(r)
                if i % 500 == 0 or i == n:
                    sys.stdout.write(f"\r- preprocessing {i}/{n} falhas={len(failed)}")
                    sys.stdout.flush()
        print(f"\n- preprocess em {round(time.time()-t0,1)}s, falhas={len(failed)}")

    path = os.path.join(OUT, "manifest.csv")
    kept = npat = 0
    with open(path, "w") as w:
        w.write("imagem,retinopatia,grupo\n")
        for _, fn, lab in items:
            if fn in failed or not os.path.exists(os.path.join(OUT, fn)):
                continue
            stem = fn[:-4]
            m = PATIENT_RE.match(stem)
            grupo = m.group(1) if m else stem
            if m:
                npat += 1
            w.write(f"{fn},{lab},{grupo}\n")
            kept += 1
    print(f"- manifest: {kept} linhas -> {path}")
    print(f"  {npat} com id de paciente (EyePACS), {kept-npat} sem (APTOS/Messidor)")


if __name__ == "__main__":
    main()
