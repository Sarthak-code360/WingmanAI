import { html, css, LitElement } from '../../assets/lit-core-2.7.4.min.js';
import { unifiedPageStyles } from './sharedPageStyles.js';

export class FeedbackView extends LitElement {
    static properties = {
        _rating: { state: true },
        _message: { state: true },
        _submitted: { state: true },
    };

    static styles = [
        unifiedPageStyles,
        css`
            .star-row {
                display: flex;
                gap: var(--space-xs);
            }

            .star {
                background: none;
                border: none;
                padding: 0;
                cursor: pointer;
                color: var(--text-muted);
                font-size: 28px;
                line-height: 1;
                transition: color var(--transition), transform var(--transition);
            }

            .star:hover {
                transform: scale(1.1);
            }

            .star.filled {
                color: var(--warning);
            }

            .submit-btn {
                align-self: flex-start;
                background: var(--accent);
                color: #ffffff;
                border: none;
                border-radius: var(--radius-sm);
                padding: 8px 16px;
                font-size: var(--font-size-sm);
                font-weight: var(--font-weight-medium);
                cursor: pointer;
                transition: background var(--transition);
            }

            .submit-btn:hover:not(:disabled) {
                background: var(--accent-hover);
            }

            .submit-btn:disabled {
                opacity: 0.5;
                cursor: default;
            }

            .thanks {
                display: flex;
                flex-direction: column;
                gap: var(--space-sm);
            }

            .thanks-title {
                color: var(--text-primary);
                font-size: var(--font-size-md);
                font-weight: var(--font-weight-semibold);
            }

            .thanks-summary {
                border: 1px solid var(--border);
                border-radius: var(--radius-sm);
                background: var(--bg-elevated);
                padding: var(--space-sm) var(--space-md);
                color: var(--text-secondary);
                font-size: var(--font-size-sm);
                white-space: pre-wrap;
            }
        `,
    ];

    constructor() {
        super();
        this._rating = 0;
        this._message = '';
        this._submitted = false;
    }

    _setRating(value) {
        this._rating = value;
    }

    _onMessageInput(e) {
        this._message = e.target.value;
    }

    _submit() {
        if (!this._message.trim()) return;
        this._submitted = true;
    }

    _reset() {
        this._rating = 0;
        this._message = '';
        this._submitted = false;
    }

    render() {
        return html`
            <div class="unified-page">
                <div class="unified-wrap">
                    <div class="page-title">Feedback</div>
                    <div class="page-subtitle">Let us know what you think — this stays on your device.</div>

                    <section class="surface">
                        ${this._submitted
                            ? html`
                                  <div class="thanks">
                                      <div class="thanks-title">Thanks for your feedback!</div>
                                      <div class="thanks-summary">Rating: ${'★'.repeat(this._rating)}${'☆'.repeat(5 - this._rating)}

${this._message}</div>
                                      <button class="submit-btn" @click=${() => this._reset()}>Submit more feedback</button>
                                  </div>
                              `
                            : html`
                                  <div class="form-grid">
                                      <div class="form-group vertical">
                                          <div class="form-label">How would you rate your experience?</div>
                                          <div class="star-row">
                                              ${[1, 2, 3, 4, 5].map(
                                                  n => html`
                                                      <button
                                                          class="star ${n <= this._rating ? 'filled' : ''}"
                                                          @click=${() => this._setRating(n)}
                                                          title="${n} star${n > 1 ? 's' : ''}"
                                                      >
                                                          ${n <= this._rating ? '★' : '☆'}
                                                      </button>
                                                  `
                                              )}
                                          </div>
                                      </div>

                                      <div class="form-group vertical">
                                          <div class="form-label">Your feedback</div>
                                          <textarea
                                              class="control"
                                              placeholder="Tell us what's working well or what could be better..."
                                              .value=${this._message}
                                              @input=${this._onMessageInput}
                                          ></textarea>
                                      </div>

                                      <button class="submit-btn" ?disabled=${!this._message.trim()} @click=${() => this._submit()}>
                                          Submit Feedback
                                      </button>
                                  </div>
                              `}
                    </section>
                </div>
            </div>
        `;
    }
}

customElements.define('feedback-view', FeedbackView);
