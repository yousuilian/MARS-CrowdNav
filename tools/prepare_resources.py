"""Install pinned, user-supplied resources locally without downloading or deserializing them."""
import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GST = 'gst_updated/results/100-gumbel_social_transformer-faster_lstm-lr_0.001-init_temp_0.5-edge_head_0-ebd_64-snl_1-snh_8-seed_1000_rand/sj/checkpoint/'
RESOURCES = {
    'dt_aci/one_step_dtai.py': 'e4cd74c35f076a2014b33f0dd7614476634721d67218526d2dd15005039bff72',
    GST + 'args.pickle': 'bd979d84b241dbb4db1f3e0b8457940ea7cd92fc1369e1f42ccabc22bb35ff1e',
    GST + 'epoch_100.pt': '0f176bd724fdd3b16faeff02efdba43321e3a00719b277f05683711ad42657f2',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path, help='Trusted GenSafeNav checkout that you are entitled to use')
    parser.add_argument('--with-gensafenav', action='store_true', help='Also prepare the official baseline policy')
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    files = [(relative, relative, digest) for relative, digest in RESOURCES.items()]
    if args.with_gensafenav:
        files.append(('trained_models/Ours_GST/checkpoints/05207.pt', 'trained_models/GensafeNav/checkpoints/05207.pt',
                      '8d6973526d2b5b14dc014ed9c46626e20657666b6d830b0e2a58e700119636a0'))
    pending = {}
    for upstream_relative, relative, expected in files:
        destination = ROOT / relative
        if destination.resolve() != destination:
            parser.error('Refusing symlinked destination: ' + relative)
        source = destination if destination.exists() else upstream / upstream_relative
        if not source.is_file():
            parser.error('Missing resource: ' + str(source))
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            parser.error('SHA-256 mismatch: ' + str(source))
        if not destination.exists():
            pending[destination] = content
    for destination, content in pending.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(content)
    print('Verified {} resources; installed {} locally.'.format(len(files), len(pending)))


if __name__ == '__main__':
    main()
