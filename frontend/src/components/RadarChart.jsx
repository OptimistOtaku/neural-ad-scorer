import {
  Radar, RadarChart, PolarGrid, PolarAngleAxis,
  PolarRadiusAxis, ResponsiveContainer, Tooltip,
} from 'recharts';

const REGION_LABELS = {
  amygdala_zone:      'Emotion',
  vmPFC:              'Decision',
  nucleus_accumbens:  'Reward',
  fusiform_face_area: 'Social',
  hippocampal:        'Memory',
  anterior_cingulate: 'Annoyance',
};

export default function NeuralRadar({ roiScores }) {
  const data = Object.entries(roiScores).map(([key, val]) => ({
    region: REGION_LABELS[key] || key,
    score: val,
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <RadarChart data={data} margin={{ top: 10, right: 30, bottom: 10, left: 30 }}>
        <PolarGrid stroke="rgba(99,130,255,0.15)" />
        <PolarAngleAxis
          dataKey="region"
          tick={{ fontSize: 12, fill: '#8090b0', fontFamily: 'Inter' }}
        />
        <PolarRadiusAxis
          angle={30}
          domain={[0, 100]}
          tick={{ fontSize: 10, fill: '#8090b0' }}
          axisLine={false}
        />
        <Radar
          dataKey="score"
          stroke="#6382ff"
          fill="#6382ff"
          fillOpacity={0.25}
          strokeWidth={2}
        />
        <Tooltip
          contentStyle={{
            background: '#0e1525',
            border: '1px solid rgba(99,130,255,0.2)',
            borderRadius: '8px',
            fontSize: '0.85rem',
            color: '#e2e8f8',
          }}
          formatter={(v) => [`${v} / 100`, 'Activation']}
        />
      </RadarChart>
    </ResponsiveContainer>
  );
}
