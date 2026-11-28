import { splitGloss, useI18n } from '../i18n.ts';

/**
 * A billing label: the German term, and in English its explanation in brackets right after it,
 * set lighter. Table headers put the explanation on its own line (see styles.css).
 */
export function Term({ text }: { text: string }) {
  const { lang } = useI18n();
  const { term, gloss } = splitGloss(text, lang);
  return (
    <>
      {term}
      {gloss && <span className="gloss"> ({gloss})</span>}
    </>
  );
}
