/** A small XML writer: elements, attributes and text, indented two spaces like most GAEB tools write. */

export interface XmlElement {
  name: string;
  attrs: Record<string, string>;
  children: XmlChild[];
}

export type XmlChild = XmlElement | string;

/** Characters XML 1.0 does not allow, even escaped. */
const INVALID_CHARS = /[\u0000-\u0008\u000B\u000C\u000E-\u001F￾￿]/g;

export function el(
  name: string,
  attrs: Record<string, string | undefined> = {},
  ...children: (XmlChild | null | undefined | false)[]
): XmlElement {
  const cleanAttrs: Record<string, string> = {};
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== undefined) cleanAttrs[key] = value;
  }
  return {
    name,
    attrs: cleanAttrs,
    children: children.filter((c): c is XmlChild => c !== null && c !== undefined && c !== false),
  };
}

/** An element holding only text, or nothing when the text is empty. */
export function textEl(name: string, text: string | undefined | null): XmlElement | null {
  if (text === undefined || text === null || text === '') return null;
  return el(name, {}, text);
}

export function escapeText(text: string): string {
  return text
    .replace(INVALID_CHARS, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

export function escapeAttr(text: string): string {
  return escapeText(text)
    .replace(/"/g, '&quot;')
    .replace(/\t/g, '&#9;')
    .replace(/\n/g, '&#10;')
    .replace(/\r/g, '&#13;');
}

function render(node: XmlElement, depth: number, out: string[]): void {
  const pad = '  '.repeat(depth);
  const attrs = Object.entries(node.attrs)
    .map(([k, v]) => ` ${k}="${escapeAttr(v)}"`)
    .join('');
  if (node.children.length === 0) {
    out.push(`${pad}<${node.name}${attrs}/>`);
    return;
  }
  if (node.children.every((c) => typeof c === 'string')) {
    out.push(`${pad}<${node.name}${attrs}>${escapeText((node.children as string[]).join(''))}</${node.name}>`);
    return;
  }
  out.push(`${pad}<${node.name}${attrs}>`);
  for (const child of node.children) {
    if (typeof child === 'string') out.push(`${pad}  ${escapeText(child)}`);
    else render(child, depth + 1, out);
  }
  out.push(`${pad}</${node.name}>`);
}

export function serialize(root: XmlElement): string {
  const out = ['<?xml version="1.0" encoding="UTF-8"?>'];
  render(root, 0, out);
  return out.join('\n') + '\n';
}
