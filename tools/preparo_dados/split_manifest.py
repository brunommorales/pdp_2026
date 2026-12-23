#!/usr/bin/env python3
"""Divide um manifesto em train/val/test AGRUPANDO por paciente e
ESTRATIFICANDO por rotulo.

Por que existe
--------------
O make_val_split.py faz isso para o HCPA, mas trabalhando sobre TFRecords ja
existentes. Aqui o mesmo criterio e' aplicado antes dos TFRecords, a partir de um
CSV, para servir ao DDR e ao EyePACS.

O agrupamento e' o ponto: os dois olhos de um paciente sao altamente
correlacionados, entao deixar um em treino e outro em teste infla a metrica.
Foi exatamente o bug P1 do HCPA, e os splits que vem com o EyePACS unificado tem
33% dos pacientes em mais de um split.

Manifesto de entrada (CSV com cabecalho):
    imagem,retinopatia,grupo
        imagem      nome do arquivo ja pre-processado
        retinopatia rotulo binario 0/1
        grupo       identificador de paciente. Quando o dataset nao fornece,
                    use o proprio nome da imagem (cada imagem vira seu grupo).

Saida: labels_train.csv / labels_val.csv / labels_test.csv (imagem,retinopatia)
no formato que o build_tfrec_from_csv.py consome.

Uso:
    python3 tools/split_manifest.py --manifest data/x/manifest.csv \
        --out data/x --ratios 0.591,0.104,0.304 --seed 42
"""
import argparse
import collections
import csv
import os
import random
import sys

SPLITS = ("train", "val", "test")


def load_manifest(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            lab = int(r["retinopatia"])
            if lab not in (0, 1):
                sys.exit(f"{path}: rotulo {lab} fora de {{0,1}} em {r['imagem']}")
            rows.append((r["imagem"].strip(), lab, r["grupo"].strip()))
    if not rows:
        sys.exit(f"{path}: vazio")
    return rows


def split_groups(rows, ratios, seed):
    """Atribui GRUPOS inteiros aos splits, mirando as cotas em numero de IMAGENS."""
    by_group = collections.defaultdict(list)
    for name, lab, grp in rows:
        by_group[grp].append((name, lab))

    # Estrato do grupo = tem alguma imagem positiva. Um paciente com um olho
    # doente conta como positivo, senao um grupo misto cairia num estrato
    # arbitrario conforme a ordem de leitura.
    strata = collections.defaultdict(list)
    for grp, imgs in by_group.items():
        strata[max(lab for _, lab in imgs)].append(grp)

    total = len(rows)
    quota = {s: total * r for s, r in zip(SPLITS, ratios)}
    got = {s: 0 for s in SPLITS}
    out = {s: [] for s in SPLITS}

    rng = random.Random(seed)
    for lab in sorted(strata):
        groups = sorted(strata[lab])          # ordem estavel antes do shuffle
        rng.shuffle(groups)
        # Grupos maiores primeiro: encaixar os grandes no fim estoura as cotas.
        groups.sort(key=lambda g: -len(by_group[g]))
        for grp in groups:
            # Split mais atrasado em relacao a sua cota (deficit relativo).
            s = max(SPLITS, key=lambda k: (quota[k] - got[k]) / quota[k] if quota[k] else -1)
            out[s].extend(by_group[grp])
            got[s] += len(by_group[grp])
    return out, by_group


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="dir onde gravar labels_<split>.csv")
    ap.add_argument("--ratios", default="0.591,0.104,0.304",
                    help="train,val,test (default = proporcao do all-tfrec-v2)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        sys.exit(f"--ratios precisa de 3 valores positivos (recebi {ratios})")
    # Normaliza: escrever a proporcao do HCPA arredondada da 0.591+0.104+0.304
    # = 0.999, e rejeitar isso seria pedantismo. Desvio grande, porem, e' erro
    # de digitacao e deve falhar.
    total_r = sum(ratios)
    if abs(total_r - 1.0) > 0.02:
        sys.exit(f"--ratios soma {total_r:.3f}, esperado ~1.0")
    ratios = tuple(r / total_r for r in ratios)

    rows = load_manifest(args.manifest)
    out, by_group = split_groups(rows, ratios, args.seed)

    os.makedirs(args.out, exist_ok=True)
    total = len(rows)
    print(f"{total} imagens, {len(by_group)} grupos, seed={args.seed}")
    for s in SPLITS:
        imgs = out[s]
        pos = sum(l for _, l in imgs)
        path = os.path.join(args.out, f"labels_{s}.csv")
        with open(path, "w") as w:
            w.write("imagem,retinopatia\n")
            for name, lab in sorted(imgs):
                w.write(f"{name},{lab}\n")
        print(f"  {s:5s}: {len(imgs):6d} ({100.0*len(imgs)/total:4.1f}%)  "
              f"prev={100.0*pos/len(imgs):4.1f}%  -> {os.path.basename(path)}")

    # Validacao: nenhum grupo pode aparecer em dois splits.
    where = {}
    for s in SPLITS:
        for name, _ in out[s]:
            where[name] = s
    bad = 0
    for grp, imgs in by_group.items():
        splits_of_group = {where[n] for n, _ in imgs}
        if len(splits_of_group) > 1:
            bad += 1
    if bad:
        sys.exit(f"ERRO: {bad} grupos ficaram em mais de um split")
    print(f"  validacao: 0 grupos divididos entre splits (de {len(by_group)})")


if __name__ == "__main__":
    main()
