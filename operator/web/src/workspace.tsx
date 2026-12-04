import {createRoot} from "react-dom/client";
import App from "./App";
import css from "./index.css?inline";

export function mountOperator(host: HTMLElement) {
  const shadow = host.attachShadow({mode: "open"});
  const style = document.createElement("style");
  style.textContent = css.replace(/:root/g, ":host") + `
    :host{display:block;--bg:var(--canvas);--accent:var(--lavender);--accent-soft:var(--lavender-wash);--run:var(--lavender);--panel:white;--panel-2:#fff;--panel-3:#f4f0fc;--border:var(--hairline);--border-strong:#d6cfe4;--fg:var(--type-ink);--fg-dim:var(--type-muted);font:var(--text-body)/1.45 var(--ui-font);color:var(--fg)}
    .card{box-shadow:var(--card-shadow);border-color:var(--hairline);background:white}
    .min-h-screen{min-height:0} main{padding:0!important} main>header>div:first-child>div{display:none}
    :host{--fg-mute:var(--type-muted);--fg-dim:var(--type-muted)}
    .text-xs,[class*="text-[10px]"],[class*="text-[11px]"]{font-size:var(--text-label);line-height:1.4}
    main .grid[style*="repeat(4"]{align-items:start}main section.card.flex-col{min-height:106px;border-top:3px solid #8d80cc}
    main section.card.flex-col:nth-child(2){border-top-color:#a89bd7}main section.card.flex-col:nth-child(3){border-top-color:#b5a9d5}
    main section.card.flex-col:nth-child(4){border-top-color:#aca0c2}
    :focus-visible{outline:2px solid var(--lavender);outline-offset:2px}
    @media(max-width:720px){button{min-height:44px}main .grid[style*="repeat(4"]{grid-template-columns:repeat(2,minmax(0,1fr))!important}}
    @media(prefers-reduced-motion:reduce){*{transition:none!important;scroll-behavior:auto!important}}
    main section.card.flex-col > div:first-child{background:#f8f6fd;padding:8px 12px}
    main section.card.flex-col > div:nth-child(2){gap:6px;padding:8px}
    main section.card.flex-col button[title],.text-sm,.btn,.input{font-size:var(--text-control)}
    .chip,.mono,.btn-sm,.row-line .k{font-size:var(--text-meta)}
    table th{background:#f8f6fc;color:var(--type-muted)} table th{font-size:var(--text-control)}table td{font-size:var(--text-body);line-height:1.4}
    .operator-filters{padding:0 0 10px}
    .operator-filters input{min-width:160px;max-width:320px;padding:6px 10px;border:1px solid var(--hairline);border-radius:7px;color:var(--fg);background:white;font:inherit}
    .operator-table-card{padding:12px}.operator-table-card h2{margin:0 0 8px;font:650 17px/1.4 var(--ui-font)}
    .operator-table-card .tbl-wrap{max-height:calc(100dvh - 178px)}.operator-table-card th{position:sticky;top:0;z-index:1;background:#f4f2f9}
    .task-link{background:transparent;border:0;padding:0;text-align:left;color:var(--lavender-strong);font-weight:600}
    .task-link:hover{text-decoration:underline}
    main > header{margin-block:0 10px}main > header[hidden]{display:none}
    .btn-primary{background:var(--lavender);border-color:var(--lavender);color:white}
    .mono{overflow-wrap:anywhere} h1{font-size:24px!important}
  `;
  const target = document.createElement("div");
  shadow.append(style, target);
  const root = createRoot(target);
  let navigation = 0;
  return {navigate(section: string) {root.render(<App section={section} navigation={++navigation}/>);}, dispose(){root.unmount();}};
}
