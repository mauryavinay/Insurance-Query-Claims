import { Component } from '@angular/core';
import { ChatComponent } from './chat.component';

@Component({
  selector: 'app-root',
  imports: [ChatComponent],
  template: '<app-chat />',
  styleUrl: './app.scss'
})
export class App {}
