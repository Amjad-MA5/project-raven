/**
 * The connection to the processing service: its address (kept across visits), an optional access
 * token (kept for this tab only), its health and the GeoTIFFs it holds. Without a connection Raven
 * simulates the processing with its example data.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { serviceClient, ServiceError, type ServiceClient, type ServiceHealth, type ServiceRaster } from './api.ts';

const URL_KEY = 'raven-service-url';
const ON_KEY = 'raven-service-on';
const TOKEN_KEY = 'raven-service-token';
export const DEFAULT_SERVICE_URL = (import.meta.env.VITE_RAVEN_API_URL as string | undefined) || 'http://localhost:8100';

export interface ServiceState {
  url: string;
  token: string;
  status: 'off' | 'connecting' | 'connected' | 'error';
  health?: ServiceHealth;
  rasters: ServiceRaster[];
  error?: ServiceError;
  client?: ServiceClient;
}

export interface ServiceActions {
  setUrl(url: string): void;
  setToken(token: string): void;
  connect(): Promise<void>;
  disconnect(): void;
  refresh(): Promise<void>;
}

const read = (storage: () => Storage, key: string) => {
  try {
    return storage().getItem(key) ?? '';
  } catch {
    return '';
  }
};
const write = (storage: () => Storage, key: string, value: string) => {
  try {
    if (value) storage().setItem(key, value);
    else storage().removeItem(key);
  } catch {
    /* storage unavailable */
  }
};

const asError = (e: unknown) => (e instanceof ServiceError ? e : new ServiceError('unknown', e instanceof Error ? e.message : String(e)));

export function useService(): [ServiceState, ServiceActions] {
  const [state, setState] = useState<ServiceState>(() => ({
    url: read(() => localStorage, URL_KEY) || DEFAULT_SERVICE_URL,
    token: read(() => sessionStorage, TOKEN_KEY),
    status: 'off',
    rasters: [],
  }));
  // A connection attempt that a newer one or a disconnect overtook must not land.
  const attempt = useRef(0);

  const connectTo = useCallback(async (url: string, token: string) => {
    const mine = ++attempt.current;
    const client = serviceClient(url, token);
    setState((s) => ({ ...s, status: 'connecting', error: undefined }));
    try {
      const health = await client.health();
      const rasters = await client.rasters();
      if (mine !== attempt.current) return;
      write(() => localStorage, URL_KEY, client.baseUrl);
      write(() => localStorage, ON_KEY, '1');
      setState((s) => ({ ...s, url: client.baseUrl, status: 'connected', health, rasters, client, error: undefined }));
    } catch (e) {
      if (mine !== attempt.current) return;
      setState((s) => ({ ...s, status: 'error', health: undefined, rasters: [], client: undefined, error: asError(e) }));
    }
  }, []);

  // Reconnect on the next visit if the last one ended connected.
  useEffect(() => {
    if (read(() => localStorage, ON_KEY) === '1') void connectTo(state.url, state.token);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const actions: ServiceActions = {
    setUrl: (url) => setState((s) => ({ ...s, url })),
    setToken: (token) => {
      write(() => sessionStorage, TOKEN_KEY, token);
      setState((s) => ({ ...s, token }));
    },
    connect: () => connectTo(state.url, state.token),
    disconnect: () => {
      attempt.current++;
      write(() => localStorage, ON_KEY, '');
      setState((s) => ({ ...s, status: 'off', health: undefined, rasters: [], client: undefined, error: undefined }));
    },
    refresh: async () => {
      const client = state.client;
      if (!client) return;
      try {
        const rasters = await client.rasters(true);
        setState((s) => (s.client === client ? { ...s, rasters } : s));
      } catch (e) {
        setState((s) => (s.client === client ? { ...s, status: 'error', client: undefined, error: asError(e) } : s));
      }
    },
  };
  return [state, actions];
}
