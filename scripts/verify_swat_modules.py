import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.explainability.swat_explainer import SWaTExplainer
from src.explainability.incident import IncidentManager
from src.dashboard.swat_service import SWaTDataService

explainer = SWaTExplainer()
service = SWaTDataService()
inc_mgr = IncidentManager()
inc_mgr.seed_default_incidents()

print('Explainer active features:', len(explainer.active_features))
print('Explainer baselines:', len(explainer.baselines))
replay = service.get_replay_data(2)
print('Replay 2 telemetry shape:', replay['df_telemetry'].shape)
print('Replay 2 scores shape:', replay['df_scores'].shape)
print('Replay 2 onset:', replay['t_onset'], 'first ensemble alert:', replay['t_first_ensemble'], 'delay:', replay['detection_delay_s'])
rep = inc_mgr.generate_markdown_report('INC-SWAT-002')
print('Report length chars:', len(rep))
print('SUCCESS!')
