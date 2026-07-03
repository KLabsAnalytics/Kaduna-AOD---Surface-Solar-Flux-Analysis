"""Master runner — executes full pipeline end-to-end."""
import subprocess, sys, os

BASE = os.path.dirname(__file__)

steps = [
    ('Statistical Analysis', ['python', os.path.join(BASE,'src','stats','statistical_analysis.py')]),
    ('ML Pipeline',          ['python', os.path.join(BASE,'src','models','ml_pipeline.py')]),
]
for name, cmd in steps:
    print(f'\n{"="*60}\nRunning: {name}\n{"="*60}')
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f'ERROR in {name}. Stopping.')
        sys.exit(1)
print('\n✓ Full pipeline complete.')
