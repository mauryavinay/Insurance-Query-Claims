import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { HttpClient } from '@angular/common/http';
import { marked } from 'marked';
import DOMPurify from 'dompurify';
import { finalize, timeout } from 'rxjs';

interface ChatMessage {
  sender: 'agent' | 'user';
  text: string;
  time: string;
  modelUsed?: string;
}

interface ChatSource {
  document?: string;
  policy_id?: string;
  insurer?: string;
  heading_path?: string;
  page?: number | string;
  text: string;
  similarity: number;
}

interface ChatResponse {
  answer: string;
  sources: ChatSource[];
  model_used?: string;
}

interface AutoSuggestionResponse {
  suggestions: string[];
}

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './chat.component.html',
  styleUrl: './chat.component.scss'
})
export class ChatComponent {
  private readonly http = inject(HttpClient);
  //private readonly apiUrl = 'http://127.0.0.1:8000/chat';
 //  private readonly autoSuggestionUrl = 'http://127.0.0.1:8000/autosuggestions';
  private readonly apiUrl =
  'https://claim-intel-rag-api-e9hkaph8ayfbcyec.centralindia-01.azurewebsites.net/chat';

private readonly autoSuggestionUrl =
  'https://claim-intel-rag-api-e9hkaph8ayfbcyec.centralindia-01.azurewebsites.net/autosuggestions';

  protected readonly messages = signal<ChatMessage[]>([
    {
      sender: 'agent',
      text: 'Hello! I’m your Claim Intelligence Assistant. Ask me a question about a policy or claim document.',
      time: 'Now'
    }
  ]);

  protected readonly isSending = signal(false);
  protected readonly isLoadingSuggestions = signal(false);
  protected readonly suggestions = signal<string[]>([]);
  protected readonly elapsedSeconds = signal(0);
  protected readonly environment = signal<'dev' | 'test'> (
    localStorage.getItem('claimEnvironment') === 'test' ? 'test' : 'dev'
  );
  protected draft = '';
  private elapsedTimer: ReturnType<typeof setInterval> | undefined;

  protected sendMessage(): void {
    const text = this.draft.trim();
    if (!text || this.isSending()) return;

    const time = this.currentTime();
    this.messages.update(items => [...items, { sender: 'user', text, time }]);
    this.draft = '';
    this.isSending.set(true);
    this.elapsedSeconds.set(0);
    this.elapsedTimer = setInterval(() => {
      this.elapsedSeconds.update(seconds => seconds + 1);
    }, 1000);

    this.http.post<ChatResponse>(this.apiUrl, {
      query: text,
      result_count: 5,
      environment: this.environment()
    }).pipe(
      timeout(180_000),
      finalize(() => {
        if (this.elapsedTimer) {
          clearInterval(this.elapsedTimer);
          this.elapsedTimer = undefined;
        }
        this.isSending.set(false);
      })
    ).subscribe({
      next: response => {
        const sourceNames = response.sources
          .map(source => source.document)
          .filter((name, index, names): name is string => !!name && names.indexOf(name) === index)
          .slice(0, 3);

        const sourceText = sourceNames.length
          ? `\n\nSources: ${sourceNames.join(', ')}`
          : '';

        this.messages.update(items => [...items, {
          sender: 'agent',
          text: response.answer + sourceText,
          time: this.currentTime(),
          modelUsed: response.model_used
        }]);

        this.suggestions.set([]);
        this.isLoadingSuggestions.set(true);
        this.http.post<AutoSuggestionResponse>(this.autoSuggestionUrl, {
          question: text,
          answer: response.answer,
          sources: response.sources,
          environment: this.environment()
        }).pipe(
          timeout(120_000),
          finalize(() => this.isLoadingSuggestions.set(false))
        ).subscribe({
          next: suggestionResponse => {
            this.suggestions.set(suggestionResponse.suggestions ?? []);
          },
          error: () => {
            this.suggestions.set([]);
          }
        });
      },
      error: error => {
        const detail = error.error?.detail ?? 'The FastAPI RAG service is unavailable.';
        this.messages.update(items => [...items, {
          sender: 'agent',
          text: `I could not answer this question: ${detail}`,
          time: this.currentTime()
        }]);
      }
    });
  }

  protected useSuggestion(text: string): void {
    this.draft = text;
  }

  protected renderMarkdown(text: string): string {
    return DOMPurify.sanitize(marked.parse(text, { async: false }) as string);
  }

  private currentTime(): string {
    return new Intl.DateTimeFormat('en', {
      hour: 'numeric',
      minute: '2-digit'
    }).format(new Date());
  }

  protected setEnvironment(environment: 'dev' | 'test'): void {
    this.environment.set(environment);
    localStorage.setItem('claimEnvironment', environment);
    this.suggestions.set([]);
  }
}
