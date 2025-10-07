import ClassifierForm from '@/components/ClassifierForm';

export default function Home() {
  return (
    <main className="min-h-screen p-8">
      <h1 className="text-3xl font-bold text-center mb-8">
        News Article Classification
      </h1>
      <ClassifierForm />
    </main>
  );
}