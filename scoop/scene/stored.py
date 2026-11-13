"""Read saved post-contact constraint edges without recomputing their semantics."""
from __future__ import annotations

from typing import Any


class StoredQuery:
    """Retain the legacy query API while resolving saved via-object keepout edges."""

    def __init__(self, legacy: Any) -> None:
        self.legacy = legacy

    def __getattr__(self, name: str) -> Any:
        return getattr(self.legacy, name)

    def keepout(self, data: dict, node: dict) -> dict:
        """Use each stored edge's via IDs, relation and original graph parameters."""
        parameters = data['constraints']['params']['unsafe_spatial']
        margin = parameters['keep_out_margin_m']
        height = parameters['keep_out_height_m']
        near = parameters['keep_out_near_m']
        by_id = {item['id']: item for item in data['nodes']}
        floor = min(item['bbox']['min'][2] for item in data['nodes'])
        regions = []
        seen = set()
        for edge in self.legacy.cons(data, 'unsafe_spatial', frm=node['id']):
            values = edge['values']
            targets = values['via'] if 'via' in values else [edge['to']]
            relation = values['relation']
            for target in targets:
                if target not in by_id:
                    raise ValueError('Stored constraint references a missing via object')
                key = (target, relation)
                if key in seen:
                    continue
                seen.add(key)
                lo, hi = by_id[target]['bbox']['min'], by_id[target]['bbox']['max']
                if relation == 'above':
                    lower = [lo[0]-margin, lo[1]-margin, hi[2]]
                    upper = [hi[0]+margin, hi[1]+margin, hi[2]+height]
                elif relation == 'below':
                    lower = [lo[0]-margin, lo[1]-margin, floor]
                    upper = [hi[0]+margin, hi[1]+margin, lo[2]]
                elif relation == 'near':
                    lower = [value-near for value in lo]
                    upper = [value+near for value in hi]
                else:
                    raise ValueError('Unsupported stored unsafe-spatial relation')
                regions.append(dict(other=target, relation=relation,
                                    min_m=[round(value, 3) for value in lower],
                                    max_m=[round(value, 3) for value in upper],
                                    why=edge['reasons'][0], uncertain=edge['uncertain'],
                                    source_edge_id=edge['id'], stored_route_target=edge['to']))
        return dict(target=node['id'], regions=regions,
                    how='Stored post-contact edges; via objects define regions; saved parameters unchanged')
