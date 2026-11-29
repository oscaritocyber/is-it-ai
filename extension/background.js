// Right click on a picture, or click the toolbar button: open the analysis window.

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: 'analyze', title: 'Is It AI? Analyze this image', contexts: ['image'] });
});

async function openWindow(url) {
  let query = '';
  if (url) {
    const job = crypto.randomUUID();                       // data: URLs are too long for the address itself
    await chrome.storage.session.set({ [job]: url });
    query = `?job=${job}`;
  }
  await chrome.windows.create({ url: `analyze.html${query}`, type: 'popup', width: 480, height: 720 });
}

chrome.contextMenus.onClicked.addListener((info) => {
  if (info.menuItemId === 'analyze') openWindow(info.srcUrl);
});
chrome.action.onClicked.addListener(() => openWindow(null));
