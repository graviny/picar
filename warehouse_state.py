"""JSON snapshots of the existing WES for the warehouse management page."""


def warehouse_state(robots, S):
    def xy(value):
        return None if value is None else [float(x) for x in value]

    return {
        'slots': {kind: [xy(slot) for slot in slots] for kind, slots in S['slots'].items()},
        'flow': S['flow'],
        'policy': S['policy'],
        'paused': S['paused'],
        'reports': [dict(report, xy=list(report['xy'])) for report in S.get('missing_reports', [])],
        'misplacements': [dict(report, xy=list(report['xy'])) for report in S.get('misplacement_reports', [])],
        'position_reports': [dict(report, xy=list(report['xy'])) for report in S.get('position_reports', [])],
        'missing_count': sum(item['state'] == 'missing' for item in S.get('items', [])),
        'robots': [
            {'name': r.name, 'pose': xy(r.pose), 'goal': xy(r.goal),
             'path': [] if r.path is None else [xy(point) for point in r.path],
             'message': r.msg}
            for r in robots
        ],
        'items': [
            {'label': item['label'], 'xy': xy(item['xy']), 'slot': xy(item['slot']),
             'target': xy(item['target']), 'robot': item['robot'], 'state': item['state'],
             'carried': bool(item.get('carried')), 'direct': bool(item.get('direct')),
             'converted': bool(item.get('converted'))}
            for item in S.get('items', []) if item['state'] not in ('gone', 'missing')
        ],
    }
