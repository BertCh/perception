import {expect, it, vi} from 'vitest';

it('round-trips the occupancy and online map layer controls through a page reload', async () => {
  const url = new URL('/test/support/demo-layer-url.html', location.href);
  const preferences = {
    'Occupancy velocity': 'occupancyVelocity',
    'Occupancy forecast': 'occupancyForecast',
    'Online map markings and curbs': 'onlineMapLines',
    'Online map elevation': 'onlineMapElevation'
  };
  const unrelated = {profile: '', groups: '4', tokens: '400', log: 'test-log'};
  for (const [key, value] of Object.entries({...unrelated, occupancy: 'recorded', onlineMap: 'odometry'})) {
    url.searchParams.set(key, value);
  }
  const iframe = document.createElement('iframe');
  iframe.src = url.href;
  iframe.title = 'Demo layer settings fixture';
  document.body.append(iframe);
  const checkbox = (name: string) => [...(iframe.contentDocument?.querySelectorAll('label.toggle') ?? [])]
    .find(label => label.textContent?.trim() === name)?.querySelector('input') as HTMLInputElement | undefined;
  const params = () => new URLSearchParams(iframe.contentWindow?.location.search);
  const startup = {timeout: 30_000, interval: 25};

  try {
    await vi.waitFor(() => expect(checkbox('Occupancy velocity')).toBeDefined(), startup);
    for (const [label, parameter] of Object.entries(preferences)) {
      expect(checkbox(label)?.checked).toBe(false);
      checkbox(label)?.click();
      await vi.waitFor(() => expect(params().has(parameter)).toBe(true));
    }

    const reloaded = new Promise<void>(resolve => iframe.addEventListener('load', () => resolve(), {once: true}));
    iframe.contentWindow!.location.reload();
    await reloaded;
    await vi.waitFor(() => {
      for (const label of Object.keys(preferences)) expect(checkbox(label)?.checked).toBe(true);
    }, startup);
    for (const [label, parameter] of Object.entries(preferences)) {
      checkbox(label)?.click();
      await vi.waitFor(() => expect(params().has(parameter)).toBe(false));
    }
    const final = params();
    for (const [key, value] of Object.entries(unrelated)) expect(final.get(key)).toBe(value);
    expect(final.get('occupancy')).toBe('recorded');
    expect(final.get('onlineMap')).toBe('odometry');
  } finally {
    iframe.remove();
  }
});
