// Classic script. Can be inlined in a page or loaded with <script src="vertex.js">.
// One worker per prepared model. Queries share the same C++ tabulation.
(() => {
  const source = '/* worker */';
  class solver {
    #worker;
    #pending = [];
    #config;
    #closed = false;

    constructor({model=2, custom='', grid, spin=.5, temperature=0, params=[], lo=0, hi, nw=256, delta}) {
      if (![0,1,2].includes(model) || !Number.isInteger(grid) || grid<1 || grid>256 ||
          !Number.isInteger(nw) || nw<2 || nw>2048 || !(spin>0 && hi>lo && delta>0) ||
          temperature<0 || ![spin,lo,hi,delta,temperature].every(Number.isFinite))
        throw Error('Check the model, grid, spin, temperature and frequency settings.');
      if (model===2) {
        if (typeof custom!=='string' || !custom.trim() || custom.includes('\0') || custom.length>1048576)
          throw Error('Choose a native text model of up to 1 MiB.');
      } else if (params.length !== (model===0 ? 2 : 4) || !params.every(Number.isFinite)) {
        throw Error('Check the model parameters.');
      }
      this.#config = {model,custom,grid,spin,temperature,params:[...params,0,0].slice(0,4),lo,hi,nw,delta};
      const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
      try { this.#worker = new Worker(url); }
      finally { URL.revokeObjectURL(url); }
      this.#worker.onmessage = ({data}) => {
        if (this.#closed) return;
        if (data.error) return this.close(Error(data.error));
        this.#pending.shift().resolve(data);
      };
      this.#worker.onerror = e => this.close(Error(e.message || 'The solver could not start.'));
      this.#worker.onmessageerror = () => this.close(Error('The solver response could not be read.'));
    }

    async point(indices, {raw=false}={}) {
      if (this.#closed) throw Error('This solver has stopped.');
      if (!Array.isArray(indices) || indices.length!==3 ||
          !indices.every(i => Number.isInteger(i) && Math.abs(i)<=1000000))
        throw Error('Use three integer momentum indices, each within ±1000000.');
      return new Promise((resolve,reject) => {
        this.#worker.postMessage({cfg:this.#config, indices, raw:!!raw});
        this.#config = null;
        this.#pending.push({resolve,reject});
      });
    }

    close(reason=new DOMException('Calculation stopped.', 'AbortError')) {
      this.#closed = true;
      this.#worker.terminate();
      for (const request of this.#pending.splice(0)) request.reject(reason);
    }
  }
  globalThis.vertex = Object.freeze({solver});
})();
