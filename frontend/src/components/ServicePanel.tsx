import { Image as ImageIcon, Mountain, RefreshCw, Server, TriangleAlert } from 'lucide-react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import { rasterFromService, type ServiceError } from '../lib/processing/api.ts';
import type { ServiceActions, ServiceState } from '../lib/processing/useService.ts';
import type { RasterFile } from '../lib/geotiff.ts';

interface Props {
  service: ServiceState;
  actions: ServiceActions;
  fmt: Format;
  onAdd: (slot: 'previous' | 'current', raster: RasterFile) => void;
}

/** Connects Raven to the processing service on the GPU machine and lists the GeoTIFFs it holds. */
export function ServicePanel({ service, actions, fmt, onAdd }: Props) {
  const { t } = useI18n();
  const connected = service.status === 'connected';
  const busy = service.status === 'connecting';
  const errorText = (e?: ServiceError) =>
    !e ? '' : e.code === 'unreachable' || e.code === 'timeout' ? t('serviceUnreachable', { url: service.url })
      : e.code === 'unauthorized' ? t('serviceUnauthorized') : t('serviceFailed', { message: e.message });
  const text = {
    off: t('serviceOff'),
    connecting: t('serviceConnecting'),
    connected: service.health
      ? `${t('serviceConnected', { pipeline: service.health.pipeline.name, device: service.health.device })}${service.health.pipeline.simulated ? ` ${t('serviceDemoPipeline')}` : ''}`
      : '',
    error: errorText(service.error),
  }[service.status];
  const pill = { off: ['neutral', 'serviceStateOff'], connecting: ['info', 'serviceStateConnecting'], connected: ['ok', 'serviceStateOn'], error: ['warning', 'serviceStateError'] } as const;
  const [tone, label] = pill[service.status];
  const rasters = service.rasters.map((r) => ({ raw: r, raster: rasterFromService(r) }));

  return (
    <section className="service">
      <header className="service-head">
        <h2>
          <Server size={16} aria-hidden /> {t('serviceTitle')}
        </h2>
        <span className={`pill pill-${tone}`}>{t(label)}</span>
      </header>
      <p className={`service-status${service.status === 'error' ? ' warn' : ''}`} role="status">{text}</p>
      {connected && service.health?.pipeline.problems?.length ? (
        <p className="service-status warn">{t('serviceProblems', { problems: service.health.pipeline.problems.join('; ') })}</p>
      ) : null}
      <form
        className="service-form"
        onSubmit={(e) => {
          e.preventDefault();
          if (connected) actions.disconnect();
          else void actions.connect();
        }}
      >
        <label className="field">
          <span>{t('serviceUrl')}</span>
          <input
            type="text"
            inputMode="url"
            spellCheck={false}
            value={service.url}
            placeholder="http://localhost:8100"
            disabled={connected || busy}
            onChange={(e) => actions.setUrl(e.target.value)}
          />
        </label>
        <label className="field">
          <span>{t('serviceToken')}</span>
          <input
            type="password"
            autoComplete="off"
            value={service.token}
            disabled={connected || busy}
            onChange={(e) => actions.setToken(e.target.value)}
          />
        </label>
        <button type="submit" className="btn" disabled={busy || (!connected && !service.url.trim())}>
          {t(connected ? 'serviceDisconnect' : 'serviceConnect')}
        </button>
      </form>

      {connected && (
        <div className="service-rasters">
          <div className="service-rasters-head">
            <strong>{t('serviceRasters', { n: rasters.length })}</strong>
            <button type="button" className="link" onClick={() => void actions.refresh()}>
              <RefreshCw size={13} aria-hidden /> {t('serviceRefresh')}
            </button>
          </div>
          {rasters.length === 0 ? (
            <p className="muted">{t('serviceNoRasters')}</p>
          ) : (
            <ul className="service-list">
              {rasters.map(({ raw, raster }) => (
                <li key={raw.fingerprint + raw.location}>
                  <span className="service-file">
                    {raw.kind === 'elevation' ? <Mountain size={15} aria-hidden /> : <ImageIcon size={15} aria-hidden />}
                    <span className="mono">{raw.file_name}</span>
                  </span>
                  <span className="muted service-facts">
                    {[
                      raw.date ? fmt.date(raw.date) : '',
                      raw.pixel_size_m ? t('filePixelSize', { cm: fmt.num(raw.pixel_size_m * 100, 1) }) : '',
                      raw.size_bytes >= 1e9 ? `${fmt.num(raw.size_bytes / 1e9, 2)} GB` : `${fmt.num(raw.size_bytes / 1e6, 0)} MB`,
                      raw.location,
                    ].filter(Boolean).join(' · ')}
                  </span>
                  {raw.ambiguous || !raster ? (
                    <span className="service-warn">
                      <TriangleAlert size={13} aria-hidden /> {t(raw.ambiguous ? 'serviceAmbiguous' : 'serviceUnreadable')}
                    </span>
                  ) : (
                    <span className="service-add">
                      <button type="button" className="btn" aria-label={t('serviceAddPrevious', { file: raw.file_name })} onClick={() => onAdd('previous', raster)}>
                        {t('serviceToPrevious')}
                      </button>
                      <button type="button" className="btn" aria-label={t('serviceAddCurrent', { file: raw.file_name })} onClick={() => onAdd('current', raster)}>
                        {t('serviceToCurrent')}
                      </button>
                    </span>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
