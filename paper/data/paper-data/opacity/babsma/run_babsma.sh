#!/bin/bash
# Runs Turbospectrum v19.1 babsma_lu on a MARCS model with the model's own abundances (all 92 elements).
# Usage: run_babsma.sh model.mod   (run in a directory with DATA -> Turbospectrum2019/COM-v19.1/DATA)
M=$1; B=$(basename $M .mod)
AB=$(sed -n '13,22p' $M | tr -s ' ' '\n' | grep -v '^$' | awk '$1>-9 && NR>2 {printf "%d %s\n", NR, $1}')
N=$(echo "$AB" | wc -l | tr -d ' ')
DYLD_FALLBACK_LIBRARY_PATH=/opt/anaconda3/lib babsma_lu > $B.babsma.log 2>&1 <<EOT
'LAMBDA_MIN:'  '1500'
'LAMBDA_MAX:'  '100000'
'LAMBDA_STEP:' '10.0'
'MODELINPUT:' '$M'
'MARCS-FILE:' '.true.'
'MODELOPAC:' '$B.opac'
'METALLICITY:'    '0.00'
'ALPHA/Fe   :'    '0.00'
'HELIUM     :'    '0.00'
'R-PROCESS  :'    '0.00'
'S-PROCESS  :'    '0.00'
'INDIVIDUAL ABUNDANCES:'   '$N'
$AB
'XIFIX:' 'T'
2.0
EOT
echo "$B rc=$? n_abund=$N"
